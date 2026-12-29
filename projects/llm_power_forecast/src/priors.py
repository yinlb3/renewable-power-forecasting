# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Physical / climatological baseline priors in capacity-unit space.

All trainable or empirical statistics are fitted strictly on training data.
Priors act as physical anchor curves u_base(t) in [0, u_max].
"""

import copy
from abc import ABC, abstractmethod

import numpy as np


def _smooth_circular(profile: np.ndarray, kernel: int) -> np.ndarray:
    """Circular moving-average smoothing along the daily profile axis."""
    k = int(kernel)
    if k <= 1:
        return profile.copy()
    half = k // 2
    padded = np.concatenate([profile[-half:], profile, profile[:half]])
    kernel_arr = np.ones(k, dtype=np.float64) / float(k)
    return np.convolve(padded, kernel_arr, mode='valid')


class PhysicalPrior(ABC):
    """
    Abstract capacity-unit baseline prior.

    Attributes:
        _kind: Prior kind identifier.
    """

    def __init__(self, kind: str) -> None:
        """
        Store prior kind identifier.

        Args:
            kind (str): Prior type name.
        """
        self._kind = str(kind)

    @property
    def kind(self) -> str:
        """Return prior kind name."""
        return self._kind

    @abstractmethod
    def fit(self, train_ts_s: np.ndarray,
            train_unit_y: np.ndarray) -> None:
        """
        Fit prior parameters on training targets only.

        Args:
            train_ts_s (np.ndarray): Training UTC seconds (N,).
            train_unit_y (np.ndarray): Training unit power y/cap (N,).
        """
        raise NotImplementedError

    @abstractmethod
    def baseline(self, query_ts_s: np.ndarray) -> np.ndarray:
        """
        Evaluate baseline unit curve at given UTC timestamps.

        Args:
            query_ts_s (np.ndarray): Target timestamps (..., S) int64.

        Returns:
            np.ndarray: Baseline unit curve (..., S) float32.
        """
        raise NotImplementedError

    def copy(self) -> 'PhysicalPrior':
        """
        Return a deep copy of this prior.

        Returns:
            PhysicalPrior: Deep copy.
        """
        return copy.deepcopy(self)


class DailyEnvelopePrior(PhysicalPrior):
    """
    Clear-sky-like upper envelope of training unit power by time-of-day.

    Uses only training unit power quantiles per daily slot, avoiding the
    heavy Z-score behavior of the main paper and avoiding any target-domain
    statistics. No latitude/longitude is required.
    """

    def __init__(self, quantile: float, smooth_kernel: int,
                 steps_per_day: int, u_max: float) -> None:
        """
        Initialize daily envelope prior.

        Args:
            quantile (float): Upper quantile per time-of-day (e.g. 0.95).
            smooth_kernel (int): Odd circular smoothing width in slots.
            steps_per_day (int): Slots per day (96 for 15-minute data).
            u_max (float): Upper physical clip for baseline.
        """
        super().__init__('daily_envelope')
        self._quantile = float(quantile)
        self._smooth_kernel = int(smooth_kernel)
        self._spd = int(steps_per_day)
        self._u_max = float(u_max)
        self._profile: np.ndarray | None = None

    def fit(self, train_ts_s: np.ndarray,
            train_unit_y: np.ndarray) -> None:
        """
        Compute per-slot training quantile profile.

        Args:
            train_ts_s (np.ndarray): Training UTC seconds.
            train_unit_y (np.ndarray): Training unit power values.
        """
        ts = np.asarray(train_ts_s, dtype=np.int64)
        y_arr = np.asarray(train_unit_y, dtype=np.float64)
        y = np.clip(y_arr, 0.0, self._u_max)
        slot = (ts % 86400) // (86400 // self._spd)
        prof = np.zeros(self._spd, dtype=np.float64)
        global_q = float(np.quantile(y, self._quantile))
        for s in range(self._spd):
            vals = y[slot == s]
            has_v = len(vals) > 0
            prof[s] = (
                float(np.quantile(vals, self._quantile))
                if has_v else global_q
            )
        self._profile = _smooth_circular(prof, self._smooth_kernel)

    def baseline(self, query_ts_s: np.ndarray) -> np.ndarray:
        """
        Return baseline curve for target timestamps.

        Args:
            query_ts_s (np.ndarray): Target UTC seconds array.

        Returns:
            np.ndarray: Baseline unit curve.
        """
        if self._profile is None:
            raise RuntimeError('Prior must be fitted on training data first.')
        ts = np.asarray(query_ts_s, dtype=np.int64)
        idx = ((ts % 86400) // (86400 // self._spd)).astype(np.int64)
        return np.clip(self._profile[idx], 0.0, self._u_max).astype(np.float32)


class MeanProfilePrior(PhysicalPrior):
    """
    Training mean climatology profile (ablation without peak physical prior).

    Used in Exp2 to test whether an upper clear-sky envelope anchor differs
    from a generic mean diurnal climatology baseline.
    """

    def __init__(self, smooth_kernel: int, steps_per_day: int,
                 u_max: float) -> None:
        """
        Initialize mean profile prior.

        Args:
            smooth_kernel (int): Circular smoothing kernel size.
            steps_per_day (int): Slots per day.
            u_max (float): Upper clip value.
        """
        super().__init__('mean_profile')
        self._smooth_kernel = int(smooth_kernel)
        self._spd = int(steps_per_day)
        self._u_max = float(u_max)
        self._profile: np.ndarray | None = None

    def fit(self, train_ts_s: np.ndarray,
            train_unit_y: np.ndarray) -> None:
        """
        Fit per-slot training mean curve.

        Args:
            train_ts_s (np.ndarray): Training UTC seconds.
            train_unit_y (np.ndarray): Training unit power values.
        """
        ts = np.asarray(train_ts_s, dtype=np.int64)
        y = np.asarray(train_unit_y, dtype=np.float64)
        slot = (ts % 86400) // (86400 // self._spd)
        prof = np.array([
            float(np.mean(y[slot == s])) if np.any(slot == s) else 0.0
            for s in range(self._spd)
        ], dtype=np.float64)
        self._profile = _smooth_circular(prof, self._smooth_kernel)

    def baseline(self, query_ts_s: np.ndarray) -> np.ndarray:
        """
        Return baseline curve for target timestamps.

        Args:
            query_ts_s (np.ndarray): Target UTC seconds array.

        Returns:
            np.ndarray: Mean profile baseline values.
        """
        if self._profile is None:
            raise RuntimeError('Prior must be fitted on training data first.')
        ts = np.asarray(query_ts_s, dtype=np.int64)
        idx = ((ts % 86400) // (86400 // self._spd)).astype(np.int64)
        return np.clip(self._profile[idx], 0.0, self._u_max).astype(np.float32)


class SolarGeometryPrior(PhysicalPrior):
    """
    Analytical clear-sky irradiance geometry prior (simplified Hottel form).

    Computes cos(zenith) from latitude/longitude and day-of-year and maps
    clear-sky transmittance * cosz_plus to unit output scaled by a scalar
    fitted on training daytime ratios.
    """

    def __init__(self, lat_deg: float, lon_deg: float, transmittance: float,
                 u_max: float) -> None:
        """
        Initialize solar geometry prior.

        Args:
            lat_deg (float): Latitude in degrees (East positive longitude).
            lon_deg (float): Longitude in degrees.
            transmittance (float): Clear-sky atmospheric transmittance factor.
            u_max (float): Upper clip value.
        """
        super().__init__('solar_geometry')
        self._lat = float(lat_deg)
        self._lon = float(lon_deg)
        self._trans = float(transmittance)
        self._u_max = float(u_max)
        self._gain = 1.0

    def _clear_unit(self, ts_s: np.ndarray) -> np.ndarray:
        """Compute clear-sky coszenith curve scaled by transmittance."""
        ts = np.asarray(ts_s, dtype=np.float64)
        days = ts / 86400.0
        doy = (days % 365.0) + 1.0
        utc_hour = (ts % 86400.0) / 3600.0
        solar_hour = utc_hour + self._lon / 15.0
        ha = np.deg2rad(15.0 * (solar_hour - 12.0))
        dec = np.deg2rad(23.45 * np.sin(2.0 * np.pi * (284.0 + doy) / 365.0))
        lat = np.deg2rad(self._lat)
        term1 = np.sin(lat) * np.sin(dec)
        term2 = np.cos(lat) * np.cos(dec) * np.cos(ha)
        cosz = term1 + term2
        return np.clip(self._trans * np.maximum(cosz, 0.0) * 1.25, 0.0, 1.0)

    def fit(self, train_ts_s: np.ndarray,
            train_unit_y: np.ndarray) -> None:
        """
        Fit single gain factor between clear curve and training unit power.

        Args:
            train_ts_s (np.ndarray): Training UTC seconds.
            train_unit_y (np.ndarray): Training unit power values.
        """
        base = self._clear_unit(train_ts_s)
        y = np.asarray(train_unit_y, dtype=np.float64)
        mask = base > 0.05
        if np.any(mask):
            ratio = y[mask] / np.maximum(base[mask], 1e-4)
            self._gain = float(np.median(ratio))
        else:
            self._gain = 1.0

    def baseline(self, query_ts_s: np.ndarray) -> np.ndarray:
        """
        Return scaled clear-sky baseline curve.

        Args:
            query_ts_s (np.ndarray): Target UTC seconds array.

        Returns:
            np.ndarray: Baseline unit values clipped to [0, u_max].
        """
        vals = self._clear_unit(query_ts_s) * self._gain
        return np.clip(vals, 0.0, self._u_max).astype(np.float32)
