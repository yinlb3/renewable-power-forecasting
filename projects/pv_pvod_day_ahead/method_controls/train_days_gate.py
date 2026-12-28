# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Post-hoc exploratory check: use linear in folds with few train days.

Observation after the XGB/RF comparison: lgbm_full loses to linear_sw_cosz
mostly when the training history is short.  Test a simple train-days gate,
EXPLAINED AS POST-HOC and not validated on independent data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PRED = ROOT / ('projects/pv_pvod_day_ahead/data/'
               'pvod_forecast_predictions_business_day_ahead.parquet')
FOLDS = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'business_day_ahead/fold_summary.csv'
)
OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'train_days_gate_business_day_ahead'
)
THRESHOLDS = [60, 90, 120, 180]
SEED = 20261222
N_BOOT = 2000


def main() -> None:
    """Write threshold table and day-cluster bootstrap contrasts."""
    data = pd.read_parquet(PRED)
    folds = pd.read_csv(FOLDS)[['fold', 'n_train_days']]
    data = data.merge(folds, on='fold', how='left')
    if data['n_train_days'].isna().any():
        raise ValueError('fold merge left missing n_train_days')
    models = ['lgbm_full', 'linear_sw_cosz']
    rows = []
    for th in THRESHOLDS:
        name = f'hybrid_lt{th}'
        data[name] = np.where(
            data['n_train_days'] < th,
            data['linear_sw_cosz'], data['lgbm_full'],
        )
        models.append(name)
    days = data['day'].astype(str)
    # Same paired calendar-day block bootstrap as pvod_forecast._bootstrap.
    sq = pd.DataFrame({
        m: ((data[m] - data['y']) / data['cap_mw']) ** 2 for m in models
    }).assign(day=days)
    sums = sq.groupby('day').sum()
    counts = data.groupby(days)['y'].size()
    rng = np.random.default_rng(SEED)
    n_day = len(sums)
    weights = np.zeros((N_BOOT, n_day), dtype='float32')
    for i in range(N_BOOT):
        weights[i] = np.bincount(
            rng.integers(0, n_day, size=n_day), minlength=n_day,
        )
    boot = np.sqrt(
        (weights @ sums.to_numpy('float64'))
        / (weights @ counts.to_numpy('float64'))[:, None]
    ) * 100.0
    for th in THRESHOLDS:
        name = f'hybrid_lt{th}'
        j = models.index(name)
        base = models.index('lgbm_full')
        diff = boot[:, j] - boot[:, base]
        rows.append({
            'threshold_train_days': th,
            'n_linear_fallback_rows': int(
                (data['n_train_days'] < th).sum()
            ),
            'n_folds_fallback': int(data.loc[
                data['n_train_days'] < th, 'fold'
            ].nunique()),
            'nrmse_pct': float(
                100.0 * np.sqrt(np.mean(
                    ((data[name] - data['y']) / data['cap_mw']) ** 2
                ))
            ),
            'ci_low_pct': float(np.percentile(boot[:, j], 2.5)),
            'ci_high_pct': float(np.percentile(boot[:, j], 97.5)),
            'diff_vs_lgbm_pp': float(diff.mean()),
            'diff_ci_low_pp': float(np.percentile(diff, 2.5)),
            'diff_ci_high_pp': float(np.percentile(diff, 97.5)),
            'prob_better': float(np.mean(diff < 0)),
        })
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / 'thresholds.csv', index=False)
    print(out.round(3).to_string(index=False))
    print('POST-HOC only; not a pre-registered improvement.')


if __name__ == '__main__':
    main()
