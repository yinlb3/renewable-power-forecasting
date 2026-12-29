# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-29
# @author yinlb
"""Shared float64 forecasting error metrics on capacity-normalized scale."""

from __future__ import annotations

import numpy as np
import pandas as pd


def basic_metrics(
    group: pd.DataFrame,
    model: str,
    include_extended: bool = False,
) -> dict:
    """Compute common error metrics for one model and one group.

    When ``include_extended`` is False (default), returned keys and values
    are identical to the historical 6-field schema.
    """
    y = group['y'].to_numpy('float64')
    p = group[model].to_numpy('float64')
    cap = group['cap_mw'].to_numpy('float64')
    error = p - y
    sse = float(np.sum(error * error))
    sst = float(np.sum((y - y.mean()) ** 2))
    out = {
        'n': int(len(group)),
        'rmse_mw': float(np.sqrt(np.mean(error * error))),
        'nrmse_cap_pct': float(
            100.0 * np.sqrt(np.mean((error / cap) ** 2))
        ),
        'mae_mw': float(np.mean(np.abs(error))),
        'bias_mw': float(np.mean(error)),
        'r2': float(1.0 - sse / sst) if sst > 0 else np.nan,
    }
    if include_extended:
        out['nmae_cap_pct'] = float(100.0 * np.mean(np.abs(error / cap)))
    return out


def relative_change_pct(base: float, current: float) -> float:
    """Relative change of current vs base in percent (negative = decrease)."""
    b = float(base)
    c = float(current)
    denom = max(abs(b), 1e-12)
    return float((c - b) / denom * 100.0)


def relative_reduction_pct(base: float, candidate: float) -> float:
    """Error reduction percentage from base to candidate (Eq. 20 style)."""
    b = float(base)
    c = float(candidate)
    denom = max(abs(b), 1e-12)
    return float((b - c) / denom * 100.0)


def paired_dm_pvalue(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    hac_lag: int = 7,
    alternative: str = 'two-sided',
) -> float:
    """Diebold-Mariano p-value on squared-error loss differential (HAC).

    alternative='less' tests whether model A has smaller loss than B;
    'two-sided' tests any difference.
    """
    from scipy.stats import t as student_t

    ya = np.asarray(y, dtype=np.float64)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    d = (ya - pa) ** 2 - (ya - pb) ** 2
    n = int(d.size)
    if n < 3:
        raise ValueError('paired_dm_pvalue requires at least 3 samples.')
    lag = min(max(int(hac_lag), 0), n - 1)
    dbar = float(np.mean(d))
    dev = d - dbar
    s2 = float(np.sum(dev * dev)) / n
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        cov = float(np.sum(dev[k:] * dev[:-k])) / n
        s2 += 2.0 * w * cov
    se = np.sqrt(max(s2, 1e-24) / n)
    stat = dbar / se
    if alternative == 'two-sided':
        return float(2.0 * student_t.sf(abs(stat), df=n - 1))
    if alternative == 'less':
        return float(student_t.cdf(stat, df=n - 1))
    raise ValueError(f'Unknown DM alternative: {alternative}')


def grouped_metrics(
    data: pd.DataFrame,
    keys: list[str],
    models: list[str],
    valid_models: list[str] | None = None,
    include_extended: bool = False,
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
            row.update(basic_metrics(group, model, include_extended))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(keys + ['nrmse_cap_pct'])
