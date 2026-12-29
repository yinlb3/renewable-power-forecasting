# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Leakage-safe input and target scalers fitted on training data only."""

import copy

import numpy as np


class FeatureScaler:
    """
    Train-fitted covariate/power feature scaler.

    Attributes:
        _mode: Scaling mode ('physical_unit', 'source_zscore' or unsafe mode).
        _cov_scales: Physical reference denominators per covariate channel.
        _cov_mean: Training covariate means (source_zscore mode).
        _cov_std: Training covariate stds (source_zscore mode).
        _p_mean: Training power mean in MW.
        _p_std: Training power std in MW.
        _fitted: Whether fit() has been called.
    """

    def __init__(self, scaling_mode: str, cov_scales: list[float],
                 zscore_eps: float) -> None:
        """
        Initialize scaler settings without fitting.

        Args:
            scaling_mode (str): One of supported scaling modes.
            cov_scales (list[float]): Physical scales per covariate channel.
            zscore_eps (float): Minimum std guard for z-score division.
        """
        self._mode = scaling_mode
        self._cov_scales = np.asarray(cov_scales, dtype=np.float64)
        self._cov_mean = None
        self._cov_std = None
        self._p_mean = 0.0
        self._p_std = 1.0
        self._zscore_eps = float(zscore_eps)
        self._fitted = False

    def fit(self, train_power_mw: np.ndarray,
            train_cov: np.ndarray) -> None:
        """
        Fit statistics using training-period rows only.

        Args:
            train_power_mw (np.ndarray): Training power in MW (N_train,).
            train_cov (np.ndarray): Training covariates (N_train, C).
        """
        p = np.asarray(train_power_mw, dtype=np.float64)
        c = np.asarray(train_cov, dtype=np.float64)
        self._p_mean = float(np.mean(p))
        self._p_std = max(float(np.std(p)), self._zscore_eps)
        self._cov_mean = np.mean(c, axis=0)
        self._cov_std = np.maximum(np.std(c, axis=0), self._zscore_eps)
        self._fitted = True

    @property
    def p_mean(self) -> float:
        """Return fitted power mean in MW."""
        return float(self._p_mean)

    @property
    def p_std(self) -> float:
        """Return fitted power std in MW."""
        return float(self._p_std)

    def _assert_fitted(self) -> None:
        """Raise if scaler has not been fitted on training data."""
        if not self._fitted:
            raise RuntimeError('FeatureScaler must be fitted on train first.')

    def transform_hist_power(self, hist_mw: np.ndarray,
                             hist_cap_mw: np.ndarray,
                             target_space: str) -> np.ndarray:
        """
        Transform historical power into model input space.

        Args:
            hist_mw (np.ndarray): Historical power MW (..., L).
            hist_cap_mw (np.ndarray): Historical capacity MW (..., L).
            target_space (str): Model target/input space ('unit' or 'zscore').

        Returns:
            np.ndarray: Transformed historical power array.
        """
        self._assert_fitted()
        arr = np.asarray(hist_mw, dtype=np.float64)
        if target_space == 'unit':
            cap_arr = np.asarray(hist_cap_mw, dtype=np.float64)
            cap_safe = np.maximum(cap_arr, 1e-3)
            return arr / cap_safe
        return (arr - self._p_mean) / self._p_std

    def transform_target(self, target_mw: np.ndarray,
                         cap_mw: np.ndarray,
                         target_space: str) -> np.ndarray:
        """
        Transform target power into model target space.

        Args:
            target_mw (np.ndarray): Target power MW (..., S).
            cap_mw (np.ndarray): Target capacity MW (...,) or (..., S).
            target_space (str): 'unit' or 'zscore'.

        Returns:
            np.ndarray: Target values in model space.
        """
        self._assert_fitted()
        arr = np.asarray(target_mw, dtype=np.float64)
        if target_space == 'unit':
            return arr / np.maximum(cap_mw, 1e-3)
        return (arr - self._p_mean) / self._p_std

    def inverse_model_output(
            self, model_out: np.ndarray, cap_mw: np.ndarray,
            target_space: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert model output into (pred_unit, pred_mw).

        Args:
            model_out (np.ndarray): Raw model output (B, S).
            cap_mw (np.ndarray): Representative target capacity (B,).
            target_space (str): 'unit' or 'zscore'.

        Returns:
            tuple[np.ndarray, np.ndarray]: pred_unit (B, S) and pred_mw (B, S).
        """
        self._assert_fitted()
        out = np.asarray(model_out, dtype=np.float64)
        cap_col = np.asarray(cap_mw, dtype=np.float64).reshape(-1, 1)
        if target_space == 'unit':
            unit = out
        else:
            mw_val = out * self._p_std + self._p_mean
            unit = mw_val / np.maximum(cap_col, 1e-3)
        mw = unit * cap_col
        return unit, mw

    def transform_cov(self, cov: np.ndarray) -> np.ndarray:
        """
        Scale covariates using physical constants or source train stats.

        Args:
            cov (np.ndarray): Covariate array (..., C).

        Returns:
            np.ndarray: Scaled covariates as float32 array.
        """
        self._assert_fitted()
        arr = np.asarray(cov, dtype=np.float64)
        if self._mode == 'physical_unit':
            return (arr / self._cov_scales.reshape(1, -1)).astype(np.float32)
        # Both source_zscore and explicitly flagged unsafe global mode apply
        # the statistics already fitted on the scaler's fit data.
        return ((arr - self._cov_mean) / self._cov_std).astype(np.float32)

    def copy(self) -> 'FeatureScaler':
        """
        Return a deep copy of this scaler.

        Returns:
            FeatureScaler: Deep copy.
        """
        return copy.deepcopy(self)
