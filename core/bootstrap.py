# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-29
# @author yinlb
"""Paired target-day cluster bootstrap for nRMSE and model contrasts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def paired_bootstrap(
    res: pd.DataFrame,
    n_boot: int,
    seed: int,
    models: list[str],
    bases: list[str] | None = None,
    include_rel: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired target-day cluster bootstrap for nRMSE and contrasts.

    ``models`` fixes column order explicitly; seed, float32 count weights
    and float64 reductions match the frozen primary protocol exactly.
    """
    if bases is None:
        bases = ['linear_swdown', 'linear_sw_cosz']
    models = [m for m in models if m in res.columns]
    cluster = res['day'].astype(str)
    squared = pd.DataFrame(
        {
            model: ((res[model] - res['y']) / res['cap_mw']) ** 2
            for model in models
        }
    )
    squared['cluster'] = cluster.to_numpy()
    sums = squared.groupby('cluster')[models].sum()
    counts = res.groupby(cluster)['y'].size()
    n_clusters = len(sums)
    weights = np.zeros((n_boot, n_clusters), dtype='float32')
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        weights[b] = np.bincount(
            rng.integers(0, n_clusters, size=n_clusters),
            minlength=n_clusters,
        )
    boot_sum = weights @ sums.to_numpy('float64')
    boot_n = weights @ counts.to_numpy('float64')
    boot_nrmse = np.sqrt(boot_sum / boot_n[:, None]) * 100.0
    ci_rows = []
    for i, model in enumerate(models):
        low, high = np.percentile(boot_nrmse[:, i], [2.5, 97.5])
        ci_rows.append({
            'model': model,
            'ci_low': float(low),
            'ci_high': float(high),
        })
    contrast_rows = []
    for base in bases:
        if base not in models:
            continue
        bi = models.index(base)
        for i, model in enumerate(models):
            if model == base:
                continue
            diff = boot_nrmse[:, i] - boot_nrmse[:, bi]
            row = {
                'contrast': f'{model} minus {base}',
                'diff_pp': float(np.mean(diff)),
                'ci_low_pp': float(np.percentile(diff, 2.5)),
                'ci_high_pp': float(np.percentile(diff, 97.5)),
                'prob_better': float(np.mean(diff < 0.0)),
            }
            if include_rel:
                rel = diff / np.maximum(boot_nrmse[:, bi], 1e-12) * 100.0
                row['rel_change_pct'] = float(np.mean(rel))
                row['rel_ci_low_pct'] = float(np.percentile(rel, 2.5))
                row['rel_ci_high_pct'] = float(np.percentile(rel, 97.5))
            contrast_rows.append(row)
    return pd.DataFrame(ci_rows), pd.DataFrame(contrast_rows)
