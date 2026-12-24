# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-24
# @author yinlb
"""Shared float64 forecasting error metrics on capacity-normalized scale."""

from __future__ import annotations

import numpy as np
import pandas as pd


def basic_metrics(group: pd.DataFrame, model: str) -> dict:
    """Compute common error metrics for one model and one group."""
    y = group['y'].to_numpy('float64')
    p = group[model].to_numpy('float64')
    cap = group['cap_mw'].to_numpy('float64')
    error = p - y
    sse = float(np.sum(error * error))
    sst = float(np.sum((y - y.mean()) ** 2))
    return {
        'n': int(len(group)),
        'rmse_mw': float(np.sqrt(np.mean(error * error))),
        'nrmse_cap_pct': float(
            100.0 * np.sqrt(np.mean((error / cap) ** 2))
        ),
        'mae_mw': float(np.mean(np.abs(error))),
        'bias_mw': float(np.mean(error)),
        'r2': float(1.0 - sse / sst) if sst > 0 else np.nan,
    }


def grouped_metrics(
    data: pd.DataFrame,
    keys: list[str],
    models: list[str],
    valid_models: list[str] | None = None,
) -> pd.DataFrame:
    """Compute model metrics by grouping keys for the given model list.

    ``models`` is passed explicitly (not read from hidden module state) so
    callers may evaluate custom model subsets without mutating globals.
    ``valid_models`` labels protocol-lead-safe models when a mixed set of
    baselines/controls is scored together.
    """
    if valid_models is None:
        valid_models = list(models)
    rows = []
    for key, group in data.groupby(keys, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        for model in models:
            row = dict(zip(keys, key))
            row['model'] = model
            row['lead_safe_valid'] = model in valid_models
            row.update(basic_metrics(group, model))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(keys + ['nrmse_cap_pct'])
