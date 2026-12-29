# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Public data adapters producing a canonical regular-grid frame.

Network downloads run only when the user explicitly executes an experiment
and only when the local cache CSV is absent. Anti-bot, HTTP 403/429 or
timeout responses raise immediately with manual download instructions;
no retries are performed.
"""

import copy
import io
import json
from abc import ABC, abstractmethod
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


class PowerWeatherFrame:
    """
    Canonical time-sorted regular-grid power, capacity and covariate frame.

    Attributes:
        _ts_s: UTC unix timestamps in seconds (N,) int64.
        _power_mw: Observed power in MW (N,) float64.
        _capacity_mw: Capacity in MW (N,) float64.
        _official_mw: Official forecast in MW (N,) float64, NaN if absent.
        _cov: Covariate matrix (N, C) float64.
        _cov_names: Ordered covariate source names.
        _nwp_issue_s: Optional NWP run init UTC seconds (N,) or None.
    """

    def __init__(self, ts_s: np.ndarray, power_mw: np.ndarray,
                 capacity_mw: np.ndarray, official_mw: np.ndarray,
                 cov: np.ndarray, cov_names: list[str],
                 nwp_issue_s: np.ndarray | None = None) -> None:
        """
        Initialize canonical frame and verify array lengths.

        Args:
            ts_s (np.ndarray): Int64 unix seconds sorted ascending.
            power_mw (np.ndarray): Power values in MW.
            capacity_mw (np.ndarray): Capacity values in MW.
            official_mw (np.ndarray): Official forecast MW or NaN array.
            cov (np.ndarray): Covariate matrix (N, C).
            cov_names (list[str]): Names for covariate columns.
            nwp_issue_s (np.ndarray | None): Optional run init timestamps.

        Raises:
            ValueError: If shapes mismatch or timestamps are unsorted.
        """
        self._ts_s = np.asarray(ts_s, dtype=np.int64)
        self._power_mw = np.asarray(power_mw, dtype=np.float64)
        self._capacity_mw = np.asarray(capacity_mw, dtype=np.float64)
        self._official_mw = np.asarray(official_mw, dtype=np.float64)
        self._cov = np.asarray(cov, dtype=np.float64)
        self._cov_names = list(cov_names)
        self._nwp_issue_s = (
            None if nwp_issue_s is None
            else np.asarray(nwp_issue_s, dtype=np.int64)
        )
        n = self._ts_s.shape[0]
        if not (self._power_mw.shape[0] == self._capacity_mw.shape[0] == n):
            raise ValueError('Power, capacity, timestamp lengths must match.')
        n_c = self._cov.shape[1]
        if self._cov.shape[0] != n or n_c != len(self._cov_names):
            raise ValueError('Covariate shape does not match timestamps.')
        if n > 1 and np.any(np.diff(self._ts_s) <= 0):
            raise ValueError('Timestamps must be strictly increasing.')
        if self._nwp_issue_s is not None and len(self._nwp_issue_s) != n:
            raise ValueError('nwp_issue_s length must match frame length.')

    @property
    def ts_s(self) -> np.ndarray:
        """Return copy of timestamps (N,) int64."""
        return self._ts_s.copy()

    @property
    def power_mw(self) -> np.ndarray:
        """Return copy of power MW (N,)."""
        return self._power_mw.copy()

    @property
    def capacity_mw(self) -> np.ndarray:
        """Return copy of capacity MW (N,)."""
        return self._capacity_mw.copy()

    @property
    def official_mw(self) -> np.ndarray:
        """Return copy of official forecast MW (N,)."""
        return self._official_mw.copy()

    @property
    def cov(self) -> np.ndarray:
        """Return copy of covariate matrix (N, C)."""
        return self._cov.copy()

    @property
    def cov_names(self) -> list[str]:
        """Return copy of covariate names."""
        return list(self._cov_names)

    def __len__(self) -> int:
        """Return number of time steps."""
        return int(self._ts_s.shape[0])

    def has_official(self) -> bool:
        """
        Check whether non-NaN official forecasts exist.

        Returns:
            bool: True if at least one finite official forecast exists.
        """
        return bool(np.isfinite(self._official_mw).any())

    @property
    def nwp_issue_s(self) -> np.ndarray | None:
        """Return copy of NWP run init timestamps or None."""
        return None if self._nwp_issue_s is None else self._nwp_issue_s.copy()

    def has_issue_times(self) -> bool:
        """Return True if run-init timestamps are available."""
        return self._nwp_issue_s is not None

    def copy(self) -> 'PowerWeatherFrame':
        """
        Return a deep copy of this frame.

        Returns:
            PowerWeatherFrame: Deep copy.
        """
        return copy.deepcopy(self)


def _causal_clean_series(s: pd.Series, freq_minutes: int) -> pd.Series:
    """Reindex to regular grid and fill gaps causally (ffill only, no bfill)."""
    s_idx = s.copy()
    step = pd.Timedelta(minutes=freq_minutes)
    grid = pd.date_range(s_idx.index[0], s_idx.index[-1], freq=step)
    reindexed = s_idx.reindex(grid)
    filled = reindexed.ffill(limit=4 * 24 * 4)
    return filled.dropna()


def _finalize_frame(df: pd.DataFrame, cov_names: list[str],
                    freq_minutes: int) -> PowerWeatherFrame:
    """Clean numeric columns causally and build a PowerWeatherFrame."""
    work = df.copy()
    has_issue = 'nwp_issue_s' in work.columns
    work = work.dropna(subset=['dt_utc'])
    work = work.sort_values('dt_utc').drop_duplicates('dt_utc', keep='last')
    work = work.set_index('dt_utc')
    clean_power = _causal_clean_series(
        work['power_mw'].astype(float), freq_minutes
    )
    if clean_power.empty:
        raise ValueError('No finite power values remain after cleaning.')
    aligned = work.reindex(clean_power.index)
    power = clean_power.clip(lower=0.0)
    cap = aligned['capacity_mw'].astype(float).ffill().dropna()
    power = power.reindex(cap.index)
    ts_s = (cap.index.view('int64') // 10**9).to_numpy(dtype=np.int64)
    cov_cols = []
    for name in cov_names:
        c_ser = aligned[name].astype(float).reindex(cap.index).ffill()
        cov_cols.append(c_ser.to_numpy(dtype=np.float64))
    cov = np.column_stack(cov_cols)
    finite_cov = np.all(np.isfinite(cov), axis=1)
    valid_rows = np.isfinite(power.to_numpy()) & finite_cov
    cap_arr = cap.to_numpy(dtype=np.float64)
    official_arr = aligned['official_mw'].astype(float).reindex(cap.index)
    off_arr = official_arr.to_numpy(dtype=np.float64)
    issue_arr = None
    if has_issue:
        issue_raw = aligned['nwp_issue_s'].reindex(cap.index)
        issue_arr = issue_raw.fillna(-1).to_numpy(dtype=np.int64)
    return PowerWeatherFrame(
        ts_s[valid_rows], power.to_numpy()[valid_rows],
        cap_arr[valid_rows], off_arr[valid_rows],
        cov[valid_rows], cov_names,
        None if issue_arr is None else issue_arr[valid_rows],
    )


def _http_get(url: str, params: dict, timeout_s: int,
              user_agent: str) -> tuple[int, bytes]:
    """Perform one HTTP GET with no retries; return status and body."""
    full_url = f'{url}?{urlencode(params)}'
    req = Request(full_url, headers={'User-Agent': user_agent})
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, 'status', 200))
            body = resp.read()
            return status, body
    except HTTPError as exc:
        return int(exc.code), b''
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f'Network request failed without retry ({type(exc).__name__}) '
            f'for {url}. Please download the data manually via browser '
            'and place it in the local cache CSV path.'
        ) from exc


class DataSourceAdapter(ABC):
    """
    Abstract interface for public/local dataset adapters.

    Attributes:
        _cfg_data: Data configuration subtree copy.
        _region: Region identifier for this adapter instance.
    """

    def __init__(self, cfg_data: dict, region: str) -> None:
        """
        Store configuration and target region.

        Args:
            cfg_data (dict): data section of config.
            region (str): Region string (e.g. 'East-Flanders').
        """
        self._cfg_data = copy.deepcopy(cfg_data)
        self._region = str(region)

    @abstractmethod
    def load(self) -> PowerWeatherFrame:
        """
        Load and return canonical regular-grid frame.

        Returns:
            PowerWeatherFrame: Loaded frame.

        Raises:
            RuntimeError: On network blocks or missing local files.
        """
        raise NotImplementedError

    def copy(self) -> 'DataSourceAdapter':
        """
        Return a deep copy of adapter configuration (no live handles).

        Returns:
            DataSourceAdapter: Deep copy.
        """
        return copy.deepcopy(self)


class EliaOpenMeteoAdapter(DataSourceAdapter):
    """
    Adapter for Elia ods032 power plus Open-Meteo radiation forecasts.

    Attributes:
        _cfg_paths: paths section of config.
        _project_dir: Subproject root Path for local data caches.
    """

    def __init__(self, cfg_data: dict, cfg_paths: dict,
                 project_dir: Path, region: str) -> None:
        """
        Initialize Elia + Open-Meteo adapter.

        Args:
            cfg_data (dict): data section of config.
            cfg_paths (dict): paths section of config.
            project_dir (Path): Subproject root directory.
            region (str): Region name ('East-Flanders' or 'West-Flanders').
        """
        super().__init__(cfg_data, region)
        self._cfg_paths = copy.deepcopy(cfg_paths)
        self._project_dir = Path(project_dir)

    def _cache_path(self) -> Path:
        """Return region-specific merged cache CSV path."""
        base = Path(self._cfg_paths['elia_cache_csv'])
        safe_region = self._region.replace(' ', '_').replace('/', '_')
        w_src = str(self._cfg_data['weather_source'])
        return (
            self._project_dir / self._cfg_paths['data_dir']
            / f'{base.stem}_{safe_region}_{w_src}.csv'
        )

    def load(self) -> PowerWeatherFrame:
        """
        Load merged frame from cache or one-time public API downloads.

        Returns:
            PowerWeatherFrame: Canonical 15-min frame.

        Raises:
            RuntimeError: If download fails, is blocked or lacks fields.
        """
        cache_file = self._cache_path()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        freq = int(self._cfg_data['freq_minutes'])
        if cache_file.is_file():
            cached = pd.read_csv(cache_file)
            cached['dt_utc'] = pd.to_datetime(cached['dt_utc'], utc=True)
            return _finalize_frame(
                cached, list(self._cfg_data['cov_columns']), freq
            )
        elia_df = self._fetch_elia()
        met_df = self._fetch_openmeteo()
        merged = pd.merge(elia_df, met_df, on='dt_utc', how='left')
        merged = merged.dropna(subset=self._cfg_data['cov_columns'])
        save_df = merged.copy()
        save_df['dt_utc'] = save_df['dt_utc'].dt.strftime('%Y-%m-%dT%H:%M:%SZ')
        save_df.to_csv(cache_file, index=False, encoding='utf-8')
        print(
            f'Saved merged local cache: {cache_file} ({len(save_df)} rows)',
            flush=True,
        )
        return _finalize_frame(
            merged, list(self._cfg_data['cov_columns']), freq
        )

    def _fetch_elia(self) -> pd.DataFrame:
        """Download filtered ods032 CSV export in one request."""
        url = self._cfg_data['elia_api_url'].replace('/records', '/exports/csv')
        where = (
            f'region = \'{self._region}\' AND resolutioncode = \'PT15M\''
        )
        params = {'where': where, 'delimiter': ','}
        status, body = _http_get(
            url, params, int(self._cfg_data['request_timeout_s']),
            'renewable-power-forecasting-literature/1.0',
        )
        if status != 200:
            raise RuntimeError(
                f'Elia CSV export returned HTTP {status} (no retry performed). '
                'Download CSV manually from '
                'https://opendata.elia.be/explore/dataset/ods032/export/ '
                f'for {self._region} and save to {self._cache_path()}.'
            )
        raw = pd.read_csv(io.BytesIO(body))
        c_cfg = self._cfg_data
        t_col = c_cfg['time_column']
        p_col = c_cfg['power_column']
        cap_col = c_cfg['capacity_column']
        off_col = c_cfg['official_forecast_column']
        if p_col not in raw.columns or t_col not in raw.columns:
            raise RuntimeError(f'Unexpected Elia columns: {list(raw.columns)}')
        out = pd.DataFrame()
        out['dt_utc'] = pd.to_datetime(raw[t_col], utc=True)
        start_ts = pd.Timestamp(c_cfg['start_date'], tz='UTC')
        end_ts = pd.Timestamp(c_cfg['end_date'], tz='UTC')
        end_ts = end_ts + pd.Timedelta(days=1)
        out = out[(out['dt_utc'] >= start_ts) & (out['dt_utc'] < end_ts)]
        out['power_mw'] = raw.loc[out.index, p_col].astype(float)
        if cap_col in raw.columns:
            out['capacity_mw'] = raw.loc[out.index, cap_col].astype(float)
        else:
            out['capacity_mw'] = float(raw[p_col].max())
        if off_col in raw.columns:
            out['official_mw'] = raw.loc[out.index, off_col].astype(float)
        else:
            out['official_mw'] = np.nan
        return out[['dt_utc', 'power_mw', 'capacity_mw', 'official_mw']]

    def _fetch_openmeteo(self) -> pd.DataFrame:
        """Download hourly radiation forecasts and interpolate to 15-min."""
        c_cfg = self._cfg_data
        if self._region == c_cfg['source_region']:
            lat = float(c_cfg['source_lat'])
            lon = float(c_cfg['source_lon'])
        else:
            lat = float(c_cfg['target_lat'])
            lon = float(c_cfg['target_lon'])
        if c_cfg['weather_source'] == 'historical_forecast':
            url = c_cfg['openmeteo_forecast_url']
        elif c_cfg['weather_source'] == 'archive_reanalysis':
            url = c_cfg['openmeteo_archive_url']
        else:
            raise ValueError(
                f"Unknown weather_source: {c_cfg['weather_source']}"
            )
        cov_cols = list(c_cfg['cov_columns'])
        params = {
            'latitude': lat,
            'longitude': lon,
            'start_date': c_cfg['start_date'],
            'end_date': c_cfg['end_date'],
            'hourly': ','.join(cov_cols),
            'timezone': 'UTC',
        }
        status, body = _http_get(
            url, params, int(c_cfg['request_timeout_s']), 'pv-research/1.0',
        )
        if status != 200:
            raise RuntimeError(
                f'Open-Meteo API returned HTTP {status} (no retry). '
                'Check API availability or download radiation data manually.'
            )
        payload = json.loads(body.decode('utf-8'))
        hourly = payload.get('hourly', {})
        if 'time' not in hourly:
            raise RuntimeError(f'Open-Meteo response missing hourly: {payload}')
        df = pd.DataFrame({'dt_utc': pd.to_datetime(hourly['time'], utc=True)})
        for col in cov_cols:
            if col not in hourly:
                raise RuntimeError(f'Open-Meteo response missing {col}')
            df[col] = hourly[col]
        df = df.set_index('dt_utc')
        rule = str(c_cfg['weather_resample_rule'])
        res = df.resample(rule).interpolate(method='linear').reset_index()
        return res


class LocalCsvAdapter(DataSourceAdapter):
    """
    Adapter reading a local CSV with explicit column mapping (e.g. PVOD).

    Attributes:
        _csv_path: Local CSV path.
    """

    def __init__(self, cfg_data: dict, region: str,
                 csv_path: Path | None = None) -> None:
        """
        Initialize local CSV adapter.

        Args:
            cfg_data (dict): data section of config (with local_csv keys).
            region (str): Region value used when region_col is non-empty.
            csv_path (Path | None): Explicit CSV path (or None to set later).
        """
        super().__init__(cfg_data, region)
        self._csv_path = Path(csv_path) if csv_path is not None else None

    def set_csv_path(self, path: Path) -> None:
        """
        Set or replace the CSV path explicitly before calling load.

        Args:
            path (Path): Local CSV file path.
        """
        self._csv_path = Path(path)

    def load(self) -> PowerWeatherFrame:
        """
        Load local CSV and map columns to canonical frame.

        Returns:
            PowerWeatherFrame: Canonical frame.

        Raises:
            RuntimeError: If CSV path is not configured or missing.
        """
        loc_cfg = self._cfg_data['local_csv']
        path = self._csv_path
        if path is None:
            raise RuntimeError(
                'local_csv_path is not configured; provide a CSV file via '
                'LocalCsvAdapter.set_csv_path or config data.local_csv_path.'
            )
        if not path.is_file():
            raise RuntimeError(f'Local CSV not found: {path}')
        raw = pd.read_csv(path)
        reg_col = loc_cfg['region_col']
        if reg_col:
            if reg_col not in raw.columns:
                raise RuntimeError(f'Region column {reg_col} missing in CSV.')
            raw = raw[raw[reg_col].astype(str) == self._region]
        t_col = loc_cfg['time_col']
        p_col = loc_cfg['power_col']
        out = pd.DataFrame()
        out['dt_utc'] = pd.to_datetime(raw[t_col], utc=True)
        out['power_mw'] = raw[p_col].astype(float)
        cap_col = loc_cfg['capacity_col']
        if cap_col:
            out['capacity_mw'] = raw[cap_col].astype(float)
        else:
            out['capacity_mw'] = float(loc_cfg['capacity_constant_mw'])
        off_col = loc_cfg['official_forecast_col']
        if off_col:
            out['official_mw'] = raw[off_col].astype(float)
        else:
            out['official_mw'] = np.nan
        issue_col = loc_cfg['nwp_issue_col']
        if issue_col:
            if issue_col not in raw.columns:
                raise RuntimeError(f'NWP issue column {issue_col} missing.')
            raw_issue = raw[issue_col]
            if pd.api.types.is_numeric_dtype(raw_issue):
                out['nwp_issue_s'] = raw_issue.astype('int64')
            else:
                dt_i = pd.to_datetime(raw_issue, utc=True)
                out['nwp_issue_s'] = (dt_i.view('int64') // 10**9).astype('int64')
        cov_src = list(loc_cfg['cov_columns'])
        for src_c in cov_src:
            if src_c not in raw.columns:
                raise RuntimeError(f'Covariate column {src_c} missing in CSV.')
            out[src_c] = raw[src_c].astype(float)
        return _finalize_frame(
            out, cov_src, int(self._cfg_data['freq_minutes'])
        )
