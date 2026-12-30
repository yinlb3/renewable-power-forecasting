# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""Pluggable time-series foundation-model (TSFM) baseline interface.

Code-only: no model weights are bundled and nothing is downloaded. Each
adapter must declare its registry name, required weight directory and
whether it accepts exogenous NWP covariates. Missing weights raise
``TSFMUnavailable`` so callers can skip the baseline explicitly.

The runner is intentionally not wired into exp1-4 (non-DL tokens are
forbidden by the deep-only registry); this module only provides the
interface for future subprojects.
"""

import copy
import importlib.util
from pathlib import Path

import numpy as np


class TSFMUnavailable(RuntimeError):
    """Raised when a TSFM baseline cannot run (missing weights/package)."""


class TSFMAdapter:
    """Base adapter: deterministic interface for zero-shot TSFM baselines.

    Subclasses override ``predict_batch``: given context ``(B, Lc, F)`` and
    horizon ``Lh`` return ``(B, Lh)`` unit-scale power forecasts.
    """

    name = 'base'
    supports_exog = True

    def __init__(self, weights_dir: str | None, device: str = 'cuda') -> None:
        self._weights = Path(weights_dir) if weights_dir else None
        self._device = str(device)
        self._ready = False

    @property
    def weights_path(self) -> Path | None:
        """Weight directory declared by the adapter."""
        return self._weights

    def availability(self) -> tuple:
        """Return (ok, reason) without loading any weights."""
        if self._weights is None:
            return False, f'{self.name}: weights_dir not configured'
        if not self._weights.is_dir():
            return False, f'{self.name}: weights_dir missing: {self._weights}'
        if not any(self._weights.iterdir()):
            return False, f'{self.name}: weights_dir is empty: {self._weights}'
        return True, 'ok'

    def load(self) -> None:
        """Load weights; raise TSFMUnavailable when not available."""
        ok, reason = self.availability()
        if not ok:
            raise TSFMUnavailable(reason)
        self._ready = True

    def predict_batch(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """Return (B, horizon) forecasts; subclasses must implement."""
        raise NotImplementedError

    def copy(self):
        """Return an independent adapter with the same settings."""
        return copy.deepcopy(self)


class ChronosAdapter(TSFMAdapter):
    """Placeholder adapter for Chronos-2 style covariate forecasting."""

    name = 'chronos2'
    supports_exog = True

    def predict_batch(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """Not implemented without local weights and package."""
        if not self._ready:
            self.load()
        raise NotImplementedError('ChronosAdapter.predict_batch')

    def copy(self):
        """Return an independent adapter with the same settings."""
        return copy.deepcopy(self)


class UniCAAdapter(TSFMAdapter):
    """Placeholder adapter for UniCA style channel-adaptive forecasting."""

    name = 'unica'
    supports_exog = True

    def predict_batch(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """Not implemented without local weights and package."""
        if not self._ready:
            self.load()
        raise NotImplementedError('UniCAAdapter.predict_batch')

    def copy(self):
        """Return an independent adapter with the same settings."""
        return copy.deepcopy(self)


_REGISTRY = {'chronos2': ChronosAdapter, 'unica': UniCAAdapter}


def list_tsfm() -> list[str]:
    """Return registered TSFM adapter names."""
    return sorted(_REGISTRY)


def build_tsfm(name: str, weights_dir: str | None,
               device: str = 'cuda') -> TSFMAdapter:
    """Build adapter by name; raises KeyError for unknown names."""
    if name not in _REGISTRY:
        raise KeyError(f'Unknown TSFM adapter: {name}; choices: {
                       list_tsfm()}')
    return _REGISTRY[name](weights_dir, device)


def tsfm_plan(configs: dict) -> list[tuple]:
    """Return [(name, ok, reason), ...] for each configured TSFM entry.

    ``configs`` maps adapter name -> {'weights_dir': str|None}. Entries
    without local weights are reported as skipped, never downloaded.
    """
    rows = []
    for name in sorted(configs):
        ok, reason = build_tsfm(name, configs[name].get('weights_dir')
                                ).availability()
        rows.append((name, ok, reason))
    return rows


def has_package(pkg: str) -> bool:
    """Whether an optional third-party package is importable."""
    return importlib.util.find_spec(pkg) is not None
