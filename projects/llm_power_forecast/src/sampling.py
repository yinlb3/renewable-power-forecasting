# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Leakage-aware sliding-window sampling and protocol splitters."""

import copy
from dataclasses import dataclass

import numpy as np
import torch

from src.batch_types import ForecastBatch
from src.datasets import PowerWeatherFrame
from src.priors import PhysicalPrior
from src.preprocess import FeatureScaler


@dataclass
class SplitSpec:
    """
    Named subset of sample positions within a WindowBank.

    Attributes:
        positions: Integer row positions into window anchor sequence.
        name: Split name label.
    """

    positions: np.ndarray
    name: str

    def __len__(self) -> int:
        """Return number of samples in split."""
        return int(self.positions.shape[0])

    def copy(self) -> 'SplitSpec':
        """Return deep copy of SplitSpec."""
        return copy.deepcopy(self)


@dataclass
class TransferSplitSet:
    """
    Explicit source-domain and target-domain split containers.

    Source fields index into src_bank; target fields index into tgt_bank.

    Attributes:
        src_train: Source-domain training split.
        src_val: Source-domain validation split.
        src_test: Source-domain held-out test split.
        tgt_few_shot: Target-domain initial adaptation segment.
        tgt_test: Target-domain held-out test segment after embargo.
    """

    src_train: SplitSpec
    src_val: SplitSpec
    src_test: SplitSpec
    tgt_few_shot: SplitSpec
    tgt_test: SplitSpec

    def copy(self) -> 'TransferSplitSet':
        """Return deep copy of TransferSplitSet."""
        return copy.deepcopy(self)


class WindowBank:
    """
    Low-memory sliding-window index over a PowerWeatherFrame.

    Stores raw series views and anchor indices only; slices are gathered
    lazily in build_batch so many window-length combinations stay in RAM
    cheaply.

    Attributes:
        _ts_s: Frame UTC timestamps (N,).
        _power: Frame power MW (N,).
        _cap: Frame capacity MW (N,).
        _official: Frame official forecast MW (N,).
        _cov: Frame covariates (N, C).
        _anchors: Valid anchor indices (M,) int64.
        _l: History steps L.
        _g: Gap steps G.
        _s: Target steps S.
        _irr_idx: Irradiance channel index in cov matrix.
    """

    def __init__(self, frame: PowerWeatherFrame, hist_steps: int,
                 target_steps: int, gap_steps: int,
                 irr_cov_index: int) -> None:
        """
        Build compact anchor index for valid windows.

        Args:
            frame (PowerWeatherFrame): Canonical input time series frame.
            hist_steps (int): L, number of historical power steps.
            target_steps (int): S, number of target power steps.
            gap_steps (int): G, steps between last observed power and target.
            irr_cov_index (int): Index of irradiance column in covariates.

        Raises:
            ValueError: If frame is too short for L, G and S.
        """
        n = len(frame)
        self._ts_s = frame.ts_s
        self._power = frame.power_mw
        self._cap = frame.capacity_mw
        self._official = frame.official_mw
        self._cov = frame.cov
        self._l = int(hist_steps)
        self._s = int(target_steps)
        self._g = int(gap_steps)
        self._irr_idx = int(irr_cov_index)
        first_a = self._l - 1
        last_a = n - 1 - self._g - self._s
        if last_a < first_a:
            raise ValueError(
                f'Frame too short ({n} steps) for L={self._l}, G={self._g}, '
                f'S={self._s} layout.'
            )
        self._anchors = np.arange(first_a, last_a + 1, dtype=np.int64)

    @property
    def size(self) -> int:
        """Return number of candidate anchor samples."""
        return int(self._anchors.shape[0])

    @property
    def n_cov(self) -> int:
        """Return covariate channel count C."""
        return int(self._cov.shape[1])

    def fit_scaler_and_prior(self, positions: np.ndarray,
                             scaler: FeatureScaler,
                             prior: PhysicalPrior) -> None:
        """
        Fit scaler and physical prior strictly on training rows.

        Args:
            positions (np.ndarray): Training window positions in bank.
            scaler (FeatureScaler): Scaler instance to fit.
            prior (PhysicalPrior): Prior instance to fit.
        """
        a = self._anchors[positions]
        l_off = np.arange(-self._l + 1, 1, dtype=np.int64)
        h_rows = a[:, None] + l_off[None, :]
        p_train = self._power[h_rows].reshape(-1)
        c_train = self._cov[h_rows].reshape(-1, self.n_cov)
        scaler.fit(p_train, c_train)

        t_rows = a[:, None] + (self._g + 1 + np.arange(self._s))[None, :]
        fut_ts = self._ts_s[t_rows]
        cap_t = np.maximum(self._cap[t_rows], 1e-3)
        unit_y = (self._power[t_rows] / cap_t).reshape(-1)
        prior.fit(fut_ts.reshape(-1), unit_y)

    def build_batch(self, positions: np.ndarray,
                    scaler: FeatureScaler, prior: PhysicalPrior,
                    input_space: str, u_max: float,
                    clip_zero: bool) -> ForecastBatch:
        """
        Materialize a ForecastBatch for selected window positions.

        batch.target_unit is always physical capacity-unit power; model
        internal z-score spaces (if any) are handled by the model and scaler.

        Args:
            positions (np.ndarray): Integer window positions to gather.
            scaler (FeatureScaler): Train-fitted feature/target scaler.
            prior (PhysicalPrior): Train-fitted physical baseline prior.
            input_space (str): Scale of batch.hist_power ('unit' or 'zscore').
            u_max (float): Upper physical unit clip.
            clip_zero (bool): Whether to clip unit targets at zero.

        Returns:
            ForecastBatch: Populated CPU tensor batch.
        """
        pos = np.asarray(positions, dtype=np.int64)
        a = self._anchors[pos]
        h_off = np.arange(-self._l + 1, 1, dtype=np.int64)[None, :]
        h_rows = a[:, None] + h_off
        t_rows = a[:, None] + (self._g + 1 + np.arange(self._s))[None, :]

        h_mw = self._power[h_rows]
        h_cap = self._cap[h_rows]
        t_mw = self._power[t_rows]
        t_cap_step = np.maximum(self._cap[t_rows], 1e-3)
        t_cap_rep = np.mean(self._cap[t_rows], axis=1)
        t_unit = np.clip(t_mw / t_cap_step, 0.0 if clip_zero else -0.5, u_max)

        hist_p = scaler.transform_hist_power(h_mw, h_cap, input_space)
        prior_b = prior.baseline(self._ts_s[t_rows])
        official_b = self._official[t_rows].astype(np.float32)
        fut_irr_b = self._cov[t_rows, self._irr_idx].astype(np.float32)

        return ForecastBatch(
            hist_power=torch.from_numpy(np.asarray(hist_p, dtype=np.float32)),
            hist_cov=torch.from_numpy(scaler.transform_cov(self._cov[h_rows])),
            fut_cov=torch.from_numpy(scaler.transform_cov(self._cov[t_rows])),
            prior_unit=torch.from_numpy(np.asarray(prior_b, dtype=np.float32)),
            target_unit=torch.from_numpy(t_unit.astype(np.float32)),
            target_mw=torch.from_numpy(t_mw.astype(np.float32)),
            capacity_mw=torch.from_numpy(t_cap_rep.astype(np.float32)),
            official_mw=torch.from_numpy(official_b),
            fut_irr_wm2=torch.from_numpy(fut_irr_b),
            fut_ts_s=torch.from_numpy(self._ts_s[t_rows].copy()),
            sample_idx=torch.from_numpy(a.copy()),
        )

    def copy(self) -> 'WindowBank':
        """Return deep copy of WindowBank."""
        return copy.deepcopy(self)


class ProtocolSplitter:
    """
    Leakage-controlled chronological and cross-region protocol splitter.

    Attributes:
        _p: protocol configuration section copy.
    """

    def __init__(self, cfg_protocol: dict) -> None:
        """
        Initialize splitter with protocol config.

        Args:
            cfg_protocol (dict): protocol section from config.yaml.
        """
        self._p = copy.deepcopy(cfg_protocol)

    def _positions_ordered(self, n: int) -> np.ndarray:
        """Return ordered or explicitly random-shuffled sample positions."""
        pos = np.arange(n, dtype=np.int64)
        if self._p['split_order'] == 'random':
            rng = np.random.default_rng(int(self._p['shuffle_split_seed']))
            pos = rng.permutation(pos)
        return pos

    def make_in_domain_splits(self, bank: WindowBank) -> dict[str, SplitSpec]:
        """
        Split one region's sample bank with explicit embargo buffers.

        Args:
            bank (WindowBank): Window bank of one region.

        Returns:
            dict[str, SplitSpec]: Mapping with train, val, test keys.
        """
        pos = self._positions_ordered(bank.size)
        m = bank.size
        n_train = int(np.floor(m * float(self._p['train_ratio'])))
        n_val = int(np.floor(m * float(self._p['val_ratio'])))
        is_rand = self._p['split_order'] == 'random'
        emb = 0 if is_rand else int(self._p['embargo_steps'])
        t_start = n_train + emb
        s_end = t_start + n_val
        test_start = s_end + emb
        train_pos = pos[:n_train]
        val_pos = pos[t_start:s_end]
        test_pos = pos[test_start:]
        if min(len(train_pos), len(val_pos), len(test_pos)) == 0:
            raise ValueError(
                'Protocol split produced an empty subset; reduce embargo_steps '
                'or provide a longer time series.'
            )
        return {
            'train': SplitSpec(train_pos, 'train'),
            'val': SplitSpec(val_pos, 'val'),
            'test': SplitSpec(test_pos, 'test'),
        }

    def make_cross_region_splits(
            self, src_bank: WindowBank, tgt_bank: WindowBank,
            few_shot_days: int,
            steps_per_day: int) -> TransferSplitSet:
        """
        Build source train/val splits and target few-shot/test splits.

        Few-shot adaptation uses only the earliest target segment followed by
        an embargo gap before the target test segment.

        Args:
            src_bank (WindowBank): Source domain window bank.
            tgt_bank (WindowBank): Target domain window bank.
            few_shot_days (int): Number of initial target days for adaptation.
            steps_per_day (int): Number of anchors per day.

        Returns:
            TransferSplitSet: Explicit source and target split containers.
        """
        src_splits = self.make_in_domain_splits(src_bank)
        emb = int(self._p['embargo_steps'])
        n_fs = int(few_shot_days) * int(steps_per_day)
        test_start = n_fs + emb
        if test_start >= tgt_bank.size:
            raise ValueError(
                f'Target bank ({tgt_bank.size}) too small for few_shot_days='
                f'{few_shot_days} plus embargo_steps={emb}.'
            )
        return TransferSplitSet(
            src_train=src_splits['train'],
            src_val=src_splits['val'],
            src_test=src_splits['test'],
            tgt_few_shot=SplitSpec(
                np.arange(0, n_fs, dtype=np.int64), 'target_few_shot'
            ),
            tgt_test=SplitSpec(
                np.arange(test_start, tgt_bank.size, dtype=np.int64),
                'target_test',
            ),
        )

    def copy(self) -> 'ProtocolSplitter':
        """Return deep copy of ProtocolSplitter."""
        return copy.deepcopy(self)
