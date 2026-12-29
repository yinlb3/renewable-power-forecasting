# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""PVOD loading, solar/POA features and strict external per-run NWP blocks."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocess import FeatureScaler
from .site import (
    SiteInfo, SiteTable, compute_poa, load_site_table, solar_angles,
)
from .utils import resolve_path


def build_features_from_nwp(nwp_mat: np.ndarray, ts_utc: pd.Series,
                            cfg: dict, info: SiteInfo) -> tuple:
    """Build (n, F_base) features from NWP matrix in nwp_columns order."""
    d_cfg = cfg['data']
    s_cfg = cfg['site']
    f_cfg = cfg['features']
    names = list(d_cfg['nwp_columns'])
    scales = np.asarray(d_cfg['cov_scales'], dtype=np.float64)
    nm = np.asarray(nwp_mat, dtype=np.float64)
    cols = [nm[:, i] / float(scales[i]) for i in range(nm.shape[1])]
    i_ghi = names.index('nwp_globalirrad')
    i_dni = names.index('nwp_directirrad')
    i_t = names.index('nwp_temperature')
    ts = pd.to_datetime(ts_utc, utc=True)
    la = np.full(len(ts), float(info.lat), dtype=np.float64)
    lo = np.full(len(ts), float(info.lon), dtype=np.float64)
    cosz, saz, caz, sha, cha = solar_angles(ts, la, lo)
    ghi, dni, temp = nm[:, i_ghi], nm[:, i_dni], nm[:, i_t]
    az = np.arctan2(saz, caz)
    poa, tcell = compute_poa(
        ghi, dni, cosz, az, info.tilt_deg,
        float(s_cfg['surface_azimuth_deg']), float(s_cfg['albedo']),
        temp, float(s_cfg['noct_c']), float(s_cfg['noct_ref_c']),
        float(s_cfg['noct_ref_wm2']),
    )
    sc_sol = float(f_cfg['solar_constant'])
    cs = np.clip(ghi / np.maximum(sc_sol * np.maximum(cosz, 0.0), 20.0), 0, 1.5)
    if f_cfg['use_solar_features']:
        doy = ts.dt.dayofyear.to_numpy('float64')
        cols.extend([
            cosz, saz, caz, sha, cha,
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
        ])
    if f_cfg['use_poa_features'] and s_cfg['use_poa']:
        sc_irr = abs(float(scales[i_ghi])) or 1000.0
        sc_t = abs(float(scales[i_t])) or 30.0
        cols.extend([poa / sc_irr, tcell / sc_t])
    return np.stack(cols, axis=1).astype('float64'), ghi, cosz, cs


class StationGrid:
    """Per-station complete local-day arrays with day-position indexing."""

    def __init__(self, station: str, days: list[str], x: np.ndarray,
                 ghi: np.ndarray, cosz: np.ndarray, cs: np.ndarray,
                 yu: np.ndarray, ym: np.ndarray, cap: np.ndarray,
                 mask: np.ndarray, site_vec: np.ndarray) -> None:
        self._station = str(station)
        self._days = list(days)
        self._x = np.asarray(x, dtype=np.float32)
        self._ghi = np.asarray(ghi, dtype=np.float64)
        self._cz = np.asarray(cosz, dtype=np.float64)
        self._cs = np.asarray(cs, dtype=np.float64)
        self._yu = np.asarray(yu, dtype=np.float32)
        self._ym = np.asarray(ym, dtype=np.float64)
        self._cap = np.asarray(cap, dtype=np.float64)
        self._mask = np.asarray(mask, dtype=np.float32)
        self._site_vec = np.asarray(site_vec, dtype=np.float32).copy()

    @property
    def station(self) -> str:
        return self._station

    @property
    def days(self) -> list[str]:
        return list(self._days)

    @property
    def n_days(self) -> int:
        return len(self._days)

    @property
    def n_steps(self) -> int:
        return int(self._x.shape[1])

    @property
    def n_base_features(self) -> int:
        return int(self._x.shape[2])

    def take(self, indices) -> dict:
        """Return sliced arrays as plain dictionary."""
        idx = np.asarray(list(indices), dtype=np.int64)
        return {
            'days': [self._days[i] for i in idx],
            'x': self._x[idx], 'ghi': self._ghi[idx], 'cz': self._cz[idx],
            'cs': self._cs[idx], 'yu': self._yu[idx], 'ym': self._ym[idx],
            'cap': self._cap[idx], 'mask': self._mask[idx],
        }

    def site_vec(self) -> np.ndarray:
        return self._site_vec.copy()

    def history_lag_features(self, start_day: int, w_days: int,
                             spd: int, lags: int,
                             gap_steps: int) -> np.ndarray:
        """Same-clock historical power/mask strictly before cutoff.

        Returns float32 array (w_days*spd, 2*lags): normalized lagged
        power values y/cap and observation masks for lag days 1..lags.
        Only steps before (start_day*spd - gap_steps) are visible.
        """
        L = int(w_days) * int(spd)
        out = np.zeros((L, 2 * int(lags)), dtype=np.float32)
        cutoff = int(start_day) * int(spd) - int(gap_steps)
        n_days = self.n_days
        for t in range(L):
            day_off, slot = divmod(t, int(spd))
            for j in range(1, int(lags) + 1):
                cand = int(start_day) + day_off - j
                step = cand * int(spd) + slot
                if (0 <= cand < n_days) and step < cutoff:
                    m = float(self._mask[cand, slot])
                    cap = float(self._cap[cand, slot])
                    val = (float(self._yu[cand, slot])
                           if (m > 0.5 and cap > 0.0) else 0.0)
                    out[t, j - 1] = val
                    out[t, int(lags) + j - 1] = m
        return out

    def replace_x(self, x_new: np.ndarray) -> 'StationGrid':
        """Return a copy with scaled base features replaced."""
        cp = self.copy()
        cp._x = np.asarray(x_new, dtype=np.float32)
        return cp

    def copy(self) -> 'StationGrid':
        return copy.deepcopy(self)


def _grid_from_rows(sub: pd.DataFrame, s: str, cfg: dict,
                    info: SiteInfo) -> StationGrid | None:
    """Build complete local-day blocks for one station DataFrame."""
    d_cfg = cfg['data']
    tz = int(d_cfg['utc_offset_hours'])
    spd = int(cfg['protocol']['steps_per_day'])
    freq_min = int(d_cfg['freq_minutes'])
    cos_floor = np.cos(np.deg2rad(float(d_cfg['zenith_daytime_deg'])))
    min_pts = int(d_cfg['min_daytime_points'])
    nwp_cols = list(d_cfg['nwp_columns'])
    cap_fb = float(np.nanmedian(sub['cap_mw'].to_numpy('float64')))
    w = sub.copy()
    utc_dt = pd.to_datetime(w['date_time_utc'], utc=True)
    w['bjt'] = utc_dt.dt.tz_localize(None) + pd.Timedelta(hours=tz)
    w = w.sort_values('bjt').drop_duplicates('bjt').set_index('bjt')
    full_idx = pd.date_range(
        w.index[0], w.index[-1], freq=f'{freq_min}min'
    )
    w = w.reindex(full_idx)
    w['dl'] = w.index.strftime('%Y-%m-%d')
    days, xs, ghs, czs, css, yus, yms, cps, mks = [], [
    ], [], [], [], [], [], [], []
    for dl, blk in w.groupby('dl', sort=True):
        if len(blk) != spd:
            continue
        nwp_m = blk[nwp_cols].to_numpy('float64')
        if not np.isfinite(nwp_m).all():
            continue
        y_raw = pd.to_numeric(blk['power'], errors='coerce').to_numpy('float64')
        y_ok = np.isfinite(y_raw)
        y_clean = np.where(y_ok, np.maximum(y_raw, 0.0), 0.0)
        cap_arr = pd.to_numeric(blk['cap_mw'
            ], errors='coerce').to_numpy('float64')
        cap_arr = np.where(np.isfinite(cap_arr
            ) & (cap_arr > 0), cap_arr, cap_fb)
        ts_u = pd.Series(blk.index - pd.Timedelta(hours=tz), index=blk.index)
        xb, gh, cz, csi = build_features_from_nwp(nwp_m, ts_u, cfg, info)
        mask = ((cz > cos_floor) & y_ok).astype('float32')
        if int(mask.sum()) < min_pts:
            continue
        y_u = np.where(mask > 0.5, np.clip(
                y_clean / cap_arr, 0, cfg['target']['u_max']), 0.0)
        days.append(str(dl))
        xs.append(xb)
        ghs.append(gh)
        czs.append(cz)
        css.append(csi)
        yus.append(y_u)
        yms.append(y_clean)
        cps.append(cap_arr)
        mks.append(mask)
    if not days:
        return None
    return StationGrid(
        s, days, np.stack(xs), np.stack(ghs), np.stack(czs), np.stack(css),
        np.stack(yus), np.stack(yms), np.stack(cps), np.stack(mks),
        info.vector(),
    )


def load_pvod_raw(cfg: dict) -> tuple[pd.DataFrame, list[str], dict]:
    """Read PVOD parquet subset and compute station capacity map."""
    d_cfg = cfg['data']
    nwp_cols = list(d_cfg['nwp_columns'])
    need = ['station', 'date_time_utc', 'power', 'cap_mw', *nwp_cols]
    path = resolve_path(cfg['paths']['pvod_parquet'])
    if not path.is_file():
        raise FileNotFoundError(f'PVOD parquet not found: {path}')
    raw = pd.read_parquet(path, columns=need)
    stations = sorted(raw['station'].unique().tolist())
    if int(d_cfg['max_stations']) > 0:
        stations = stations[:int(d_cfg['max_stations'])]
    raw = raw[raw['station'].isin(stations)].copy()
    cap_map = {
        s: float(np.nanmedian(raw.loc[raw['station'] == s, 'cap_mw'].values))
        for s in stations
    }
    return raw, stations, cap_map


def load_pvod_grids(cfg: dict) -> tuple[dict[str, StationGrid], SiteTable]:
    """Build StationGrid per station from complete valid PVOD days."""
    raw, stations, cap_map = load_pvod_raw(cfg)
    meta_path = resolve_path(cfg['paths']['pvod_metadata'])
    site_table = load_site_table(meta_path, cap_map)
    grids = {}
    for s in stations:
        sg = _grid_from_rows(raw[raw['station'] == s
            ], s, cfg, site_table.get(s))
        if sg is None:
            raise RuntimeError(f'Station {s} has zero complete valid days.')
        grids[s] = sg
    return grids, site_table


def fit_train_scaler(arrays_list: list[np.ndarray]) -> FeatureScaler:
    """Fit a FeatureScaler on concatenated 2D training feature rows."""
    non_empty = [a for a in arrays_list if a.shape[0] > 0]
    if not non_empty:
        raise ValueError('No training feature rows available for scaler.')
    return FeatureScaler().fit(np.concatenate(non_empty, axis=0))


def load_external_table(cfg: dict) -> pd.DataFrame:
    """Load external per-run NWP parquet with required schema columns."""
    path = resolve_path(cfg['paths']['external_nwp_parquet'])
    if not path.is_file():
        raise FileNotFoundError(f'External NWP parquet missing: {path}')
    df = pd.read_parquet(Path(path))
    nwp_cols = list(cfg['data']['nwp_columns'])
    need = {'station', 'run_time', 'valid_time', *nwp_cols}
    if not need.issubset(set(df.columns)):
        raise ValueError(f'External NWP missing columns: {need - set(
                    df.columns)}')
    out = df.copy()
    out['run_utc'] = pd.to_datetime(out['run_time'], utc=True)
    out['val_utc'] = pd.to_datetime(out['valid_time'], utc=True)
    return out.sort_values(['station', 'run_utc', 'val_utc'])


def extract_run_window(ext_s: pd.DataFrame, pv_s: pd.DataFrame, run_t,
                       cfg: dict, info: SiteInfo) -> dict | None:
    """Extract one run's full window_days blocks aligned exactly to PVOD y.

    Returns dict with x(L,F), ghi, cz, cs, yu, ym, cap, mask, lead_norm, and
    run_t/valid times, or None if coverage/integrity checks fail.
    """
    d_cfg = cfg['data']
    s_cfg = cfg['strategy']
    tz = int(d_cfg['utc_offset_hours'])
    spd = int(cfg['protocol']['steps_per_day'])
    w_days = int(cfg['split']['window_days'])
    L = w_days * spd
    cos_floor = np.cos(np.deg2rad(float(d_cfg['zenith_daytime_deg'])))
    min_pts = int(d_cfg['min_daytime_points'])
    nwp_cols = list(d_cfg['nwp_columns'])

    run_ts = pd.Timestamp(run_t)
    if run_ts.tzinfo is None:
        run_ts = run_ts.tz_localize('UTC')
    else:
        run_ts = run_ts.tz_convert('UTC')
    run_loc_day = (run_ts.tz_localize(None) + pd.Timedelta(
            hours=tz)).normalize()
    off = int(s_cfg['run_day_offset_days'])
    start_loc = run_loc_day + pd.Timedelta(days=off)
    end_loc = start_loc + pd.Timedelta(days=w_days)
    start_utc_naive = start_loc - pd.Timedelta(hours=tz)
    end_utc_naive = end_loc - pd.Timedelta(hours=tz)
    exp_utc = pd.date_range(
        start_utc_naive, periods=L,
        freq=f"{int(d_cfg['freq_minutes'])}min", tz='UTC',
    )
    start_utc_aware = start_utc_naive.tz_localize('UTC')
    end_utc_aware = end_utc_naive.tz_localize('UTC')

    cand = ext_s[ext_s['run_utc'] == run_ts]
    sel_t = (cand['val_utc'] >= start_utc_aware) & (
        cand['val_utc'] < end_utc_aware
    )
    cand = cand[sel_t].sort_values('val_utc')
    cand = cand.drop_duplicates('val_utc', keep='last')
    exp_naive = exp_utc.tz_localize(None)
    got_ser = pd.to_datetime(cand['val_utc'], utc=True).dt.tz_localize(None)
    got_naive = pd.DatetimeIndex(got_ser.values)
    if len(got_naive) != L or not np.array_equal(
        got_naive.values, exp_naive.values
    ):
        return None
    nwp_m = cand[nwp_cols].to_numpy('float64')
    if not np.isfinite(nwp_m).all():
        return None

    pv = pv_s.copy()
    pv['u'] = pd.to_datetime(pv['date_time_utc'], utc=True).dt.tz_localize(None)
    pv = pv.drop_duplicates('u', keep='last').set_index('u')
    pv_al = pv.reindex(exp_naive)
    y_raw = pd.to_numeric(pv_al['power'], errors='coerce').to_numpy('float64')
    y_ok = np.isfinite(y_raw)
    cap_fb = float(np.nanmedian(pv['cap_mw'].to_numpy('float64')))
    cap_arr = pd.to_numeric(pv_al['cap_mw'
        ], errors='coerce').to_numpy('float64')
    cap_arr = np.where(np.isfinite(cap_arr) & (cap_arr > 0), cap_arr, cap_fb)
    xb, gh, cz, csi = build_features_from_nwp(
        nwp_m, pd.Series(exp_utc), cfg, info
    )
    mask = ((cz > cos_floor) & y_ok).astype('float32')
    mask_2d = mask.reshape(w_days, spd)
    if int((mask_2d.sum(axis=1) >= min_pts).sum()) < w_days:
        return None
    y_clean = np.where(y_ok, np.maximum(y_raw, 0.0), 0.0)
    yu = np.where(mask > 0.5, np.clip(
            y_clean / cap_arr, 0, cfg['target']['u_max']), 0.0)
    td_s = pd.Series((exp_utc - run_ts).total_seconds())
    lead_h = td_s.to_numpy('float64') / 3600.0
    day_labels = [
        (start_loc + pd.Timedelta(days=d_i)).strftime('%Y-%m-%d')
        for d_i in range(w_days)
    ]
    day_arr = np.repeat(np.asarray(day_labels, dtype='U10'), spd).astype('U10')
    return {
        'x': xb.astype('float32'), 'ghi': gh, 'cz': cz, 'cs': csi,
        'yu': yu.astype('float32'), 'ym': y_clean.astype('float64'),
        'cap': cap_arr.astype('float64'), 'mask': mask,
        'lead_norm': (lead_h / max(w_days * 24.0, 1.0)).astype('float32'),
        'day_arr': day_arr.astype('U10'),
        'start_day': start_loc.strftime('%Y-%m-%d'),
    }
