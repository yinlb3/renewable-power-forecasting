# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-24
# @author yinlb
"""Compatibility wrapper for cases/pv_pvod_day_ahead/pvod_forecast.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CASE_SCRIPT = (
    ROOT / 'cases' / 'pv_pvod_day_ahead' / 'pvod_forecast.py'
)


def _load_case_module():
    """Load the case forecast module by file path."""
    spec = importlib.util.spec_from_file_location(
        '_case_pvod_forecast', CASE_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load case script: {CASE_SCRIPT}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_case = _load_case_module()
for _key in dir(_case):
    if not _key.startswith('__'):
        globals()[_key] = getattr(_case, _key)


def _grouped_metrics(data, keys):
    """Group metrics using this wrapper module's current MODELS."""
    return _case.core_metrics.grouped_metrics(
        data, keys, list(MODELS), list(VALID_MODELS)
    )


def _bootstrap(res, n_boot, seed, bases=None):
    """Bootstrap using this wrapper module's current MODELS."""
    return _case.core_bootstrap.paired_bootstrap(
        res, n_boot, seed, list(MODELS), bases=bases
    )


if __name__ == '__main__':
    main()
