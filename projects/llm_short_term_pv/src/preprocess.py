# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Leakage-safe feature standardization fitted on training rows only."""

import copy

import numpy as np


class FeatureScaler:
    """Z-score scaler storing float64 mean and std fitted on train only."""

    def __init__(self) -> None:
        self._mean = None
        self._std = None

    def fit(self, x: np.ndarray) -> 'FeatureScaler':
        """Fit mean and std on 2D array rows."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError('FeatureScaler.fit expects non-empty 2D input.')
        self._mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        self._std = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Transform input array using fitted statistics."""
        if self._mean is None or self._std is None:
            raise RuntimeError('FeatureScaler used before fit().')
        return (np.asarray(x, dtype=np.float64) - self._mean) / self._std

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """Fit and transform in one call."""
        return self.fit(x).transform(x)

    @property
    def fitted(self) -> bool:
        """Whether scaler has been fitted."""
        return self._mean is not None

    def copy(self) -> 'FeatureScaler':
        """Return a deep copy."""
        return copy.deepcopy(self)
