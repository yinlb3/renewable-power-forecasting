# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Explicit business three-timestamp window indexing (issue/publish/cutoff).

Separates three distinct timestamps that are often confused:
  1. NWP issue time (e.g. 12:00 UTC on D-2): selects which forecast batch is used;
  2. NWP publish/arrival time (issue + publish_lag_hours): must be <= cutoff;
  3. Power observation cutoff (e.g. 08:00 BJT on D-1): all input power timestamps
     are strictly <= cutoff, while target window timestamps are all > cutoff.

Timestamps are looked up by exact epoch seconds rather than positional offsets,
so missing grid points or partial days never shift labels onto wrong times.
"""

import copy

import numpy as np
import torch

from src.batch_types import ForecastBatch
from src.datasets import PowerWeatherFrame
from src.priors import PhysicalPrior
from src.preprocess import FeatureScaler
from src.sampling import WindowBank

_BJT_OFFSET_S = 8 * 3600


class TimedWindowBank:
    """
    Duck-compatible window bank aligned by explicit business timestamps.

    Provides the same public interface used by runners, splitters and batch
    loaders as sampling.WindowBank: size, n_cov, fit_scaler_and_prior and
    build_batch, plus public read-only timestamp arrays for audits.

    Attributes:
        _ts_s: Frame UTC timestamps (N,).
        _power: Frame power MW (N,).
        _cap: Frame capacity MW (N,).
        _official: Frame official forecast MW (N,).
        _cov: Frame covariates (N, C).
        _irr_idx: Irradiance covariate index.
        _hist_rows: Historical power row indices (M, L).
        _fut_rows: Target window row indices (M, S).
        _hist_ts: Historical timestamps (M, L) int64.
        _issue_ts: NWP batch issue timestamps (M,) int64.
        _publish_ts: NWP batch publish timestamps (M,) int64.
        _cutoff_ts: Power observation cutoff timestamps (M,) int64.
        _tgt_start_ts: Target start timestamps (M,) int64.
        _skipped: Number of candidate target days skipped (incomplete grid).
    """

    def __init__(self, frame: PowerWeatherFrame, cfg_timing: dict,
                 cfg_protocol: dict, cfg_data: dict) -> None:
        """
        Build business-aligned sample windows from exact timestamps.

        Args:
            frame (PowerWeatherFrame): Canonical time-sorted input frame.
            cfg_timing (dict): timing section of config.
            cfg_protocol (dict): protocol section of config (L, S lengths).
            cfg_data (dict): data section (freq_minutes).

        Raises:
            ValueError: If required issue labels are missing, publish time is
                after cutoff, or windows cannot be constructed.
        """
        if bool(cfg_timing['require_issue_match']) and not frame.has_issue_times():
            raise ValueError(
                'timing.require_issue_match=True but the data source provides '
                'no NWP run-init timestamps. Use a run-indexed CSV with '
                'data.local_csv.nwp_issue_col or disable require_issue_match.'
            )
        self._ts_s = frame.ts_s
        self._power = frame.power_mw
        self._cap = frame.capacity_mw
        self._official = frame.official_mw
        self._cov = frame.cov
        self._issue_col = frame.nwp_issue_s
        self._irr_idx = int(cfg_data['irradiance_cov_index'])
        freq_s = int(cfg_data['freq_minutes']) * 60
        l_steps = int(cfg_protocol['hist_steps'])
        s_steps = int(cfg_protocol['target_steps'])

        row_of_ts = {int(t): idx for idx, t in enumerate(self._ts_s)}
        day_nums = np.unique((self._ts_s + _BJT_OFFSET_S) // 86400)
        issue_h_utc = int(cfg_timing['issue_hour_utc'])
        tot_bjt_h = issue_h_utc + 8
        day_shift = tot_bjt_h // 24
        hour_bjt = tot_bjt_h % 24
        run_off = int(cfg_timing['run_day_offset'])
        cut_off_day = int(cfg_timing['cutoff_day_offset'])
        cut_hour_bjt = int(cfg_timing['cutoff_hour_bjt'])
        tgt_start_h = int(cfg_timing['target_start_hour_bjt'])
        lag_s = int(cfg_timing['publish_lag_hours']) * 3600
        include_cut = bool(cfg_timing['include_cutoff_power'])
        use_issue_filter = bool(cfg_timing['use_issue_filter'])

        h_lists, f_lists = [], []
        iss_l, pub_l, cut_l, t0_l = [], [], [], []
        skipped = 0
        for d in day_nums:
            d_int = int(d)
            issue_utc = (d_int + run_off + day_shift) * 86400 + hour_bjt * 3600 - _BJT_OFFSET_S
            pub_utc = issue_utc + lag_s
            cutoff_utc = (
                (d_int + cut_off_day) * 86400 + cut_hour_bjt * 3600 - _BJT_OFFSET_S
            )
            tgt_start = d_int * 86400 - _BJT_OFFSET_S + tgt_start_h * 3600
            if pub_utc > cutoff_utc:
                raise ValueError(
                    f'NWP publish time exceeds power cutoff for day index {d_int}: '
                    f'publish={pub_utc}, cutoff={cutoff_utc}. Check timing config.'
                )
            t_hist = np.arange(end_h := cutoff_utc, dtype=np.int64)
            if include_cut:
                hist_ts = end_h - np.arange(l_steps - 1, -1, -1, dtype=np.int64) * freq_s
            else:
                hist_end = cutoff_utc - freq_s
                hist_ts = hist_end - np.arange(l_steps - 1, -1, -1, dtype=np.int64) * freq_s
            fut_ts = tgt_start + np.arange(s_steps, dtype=np.int64) * freq_s
            del t_hist
            all_t = np.concatenate([hist_ts, fut_ts])
            if any(int(t) not in row_of_ts for t in all_t):
                skipped += 1
                continue
            h_rows = np.array([row_of_ts[int(t)] for t in hist_ts], dtype=np.int64)
            f_rows = np.array([row_of_ts[int(t)] for t in fut_ts], dtype=np.int64)
            if use_issue_filter and self._issue_col is not None:
                if not np.all(self._issue_col[f_rows] == issue_utc):
                    skipped += 1
                    continue
            if int(hist_ts.max()) > cutoff_utc or int(fut_ts.min()) <= cutoff_utc:
                raise RuntimeError('Internal timestamp legality check failed.')
            h_lists.append(h_rows)
            f_lists.append(f_rows)
            iss_l.append(issue_utc)
            pub_l.append(pub_utc)
            cut_l.append(cutoff_utc)
            t0_l.append(tgt_start)

        if not h_lists:
            raise ValueError(
                f'No complete business-aligned windows could be built '
                f'(skipped {skipped} candidate days). Check history/target lengths '
                'and NWP run labels.'
            )
        self._hist_rows = np.stack(h_lists)
        self._fut_rows = np.stack(f_lists)
        self._hist_ts = np.stack([
            self._ts_s[r] for r in self._hist_rows
        ])
        self._issue_ts = np.array(iss_l, dtype=np.int64)
        self._publish_ts = np.array(pub_l, dtype=np.int64)
        self._cutoff_ts = np.array(cut_l, dtype=np.int64)
        self._tgt_start_ts = np.array(t0_l, dtype=np.int64)
        self._anchor_idx = self._hist_rows[:, -1].copy()
        self._skipped = int(skipped)

    @property
    def size(self) -> int:
        """Return number of valid business-aligned samples."""
        return int(self._hist_rows.shape[0])

    @property
    def n_cov(self) -> int:
        """Return number of covariate channels."""
        return int(self._cov.shape[1])

    @property
    def skipped_count(self) -> int:
        """Return count of candidate days skipped during construction."""
        return self._skipped

    @property
    def hist_ts_s(self) -> np.ndarray:
        """Return historical power timestamps (M, L) int64."""
        return self._hist_ts.copy()

    @property
    def issue_ts_s(self) -> np.ndarray:
        """Return NWP issue timestamps (M,) int64."""
        return self._issue_ts.copy()

    @property
    def publish_ts_s(self) -> np.ndarray:
        """Return NWP publish timestamps (M,) int64."""
        return self._publish_ts.copy()

    @property
    def cutoff_ts_s(self) -> np.ndarray:
        """Return power observation cutoff timestamps (M,) int64."""
        return self._cutoff_ts.copy()

    @property
    def target_start_ts_s(self) -> np.ndarray:
        """Return target start timestamps (M,) int64."""
        return self._tgt_start_ts.copy()

    def fit_scaler_and_prior(self, positions: np.ndarray,
                             scaler: FeatureScaler,
                             prior: PhysicalPrior) -> None:
        """
        Fit scaler and prior on source training windows only.

        Args:
            positions (np.ndarray): Training sample positions.
            scaler (FeatureScaler): Scaler fitted on historical observations.
            prior (PhysicalPrior): Prior fitted on training targets.
        """
        pos = np.asarray(positions, dtype=np.int64)
        p_vals = self._power[self._hist_rows[pos]].reshape(-1)
        c_vals = self._cov[self._hist_rows[pos]].reshape(-1, self.n_cov)
        scaler.fit(p_vals, c_vals)
        fut_r = self._fut_rows[pos]
        fut_ts = self._ts_s[fut_r]
        unit_y = self._power[fut_r] / np.maximum(self._cap[fut_r], 1e-3)
        prior.fit(fut_ts.reshape(-1), unit_y.reshape(-1))

    def build_batch(self, positions: np.ndarray,
                    scaler: FeatureScaler, prior: PhysicalPrior,
                    input_space: str, u_max: float,
                    clip_zero: bool) -> ForecastBatch:
        """
        Materialize one ForecastBatch from timestamp-indexed rows.

        Args:
            positions (np.ndarray): Sample positions to include.
            scaler (FeatureScaler): Train-fitted feature scaler.
            prior (PhysicalPrior): Train-fitted physical baseline prior.
            input_space (str): Scale for batch.hist_power ('unit' or 'zscore').
            u_max (float): Upper capacity-unit clip.
            clip_zero (bool): Whether to clip unit targets at zero.

        Returns:
            ForecastBatch: Populated CPU tensor batch.
        """
        pos = np.asarray(positions, dtype=np.int64)
        hr = self._hist_rows[pos]
        fr = self._fut_rows[pos]
        h_mw = self._power[hr]
        h_cap = self._cap[hr]
        t_mw = self._power[fr]
        t_cap_step = np.maximum(self._cap[fr], 1e-3)
        t_cap_rep = np.mean(self._cap[fr], axis=1)
        t_unit = np.clip(t_mw / t_cap_step, 0.0 if clip_zero else -0.5, u_max)
        hist_p = scaler.transform_hist_power(h_mw, h_cap, input_space)
        prior_b = prior.baseline(self._ts_s[fr])
        return ForecastBatch(
            hist_power=torch.from_numpy(np.asarray(hist_p, dtype=np.float32)),
            hist_cov=torch.from_numpy(scaler.transform_cov(self._cov[hr])),
            fut_cov=torch.from_numpy(scaler.transform_cov(self._cov[fr])),
            prior_unit=torch.from_numpy(np.asarray(prior_b, dtype=np.float32)),
            target_unit=torch.from_numpy(t_unit.astype(np.float32)),
            target_mw=torch.from_numpy(t_mw.astype(np.float32)),
            capacity_mw=torch.from_numpy(t_cap_rep.astype(np.float32)),
            official_mw=torch.from_numpy(self._official[fr].astype(np.float32)),
            fut_irr_wm2=torch.from_numpy(self._cov[fr, self._irr_idx].astype(np.float32)),
            fut_ts_s=torch.from_numpy(self._ts_s[fr].copy()),
            sample_idx=torch.from_numpy(self._anchor_idx[pos].copy()),
        )

    def copy(self) -> 'TimedWindowBank':
        """Return a deep copy of this timed window bank."""
        return copy.deepcopy(self)


def build_window_bank(cfg_arm: dict, frame: PowerWeatherFrame,
                      irr_cov_index: int) -> WindowBank | TimedWindowBank:
    """
    Build either timestamp-aligned or legacy positional window bank.

    Args:
        cfg_arm (dict): Resolved arm configuration dictionary.
        frame (PowerWeatherFrame): Input canonical frame.
        irr_cov_index (int): Irradiance covariate column index.

    Returns:
        WindowBank | TimedWindowBank: Window bank instance.
    """
    if bool(cfg_arm['timing']['enabled']):
        return TimedWindowBank(
            frame, cfg_arm['timing'], cfg_arm['protocol'], cfg_arm['data']
        )
    p = cfg_arm['protocol']
    return WindowBank(
        frame, p['hist_steps'], p['target_steps'], p['gap_steps'], irr_cov_index
    )
