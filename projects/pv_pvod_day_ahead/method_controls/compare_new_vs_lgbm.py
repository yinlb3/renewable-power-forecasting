# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Bootstrap contrasts of the new baselines against lgbm_full."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TD = ROOT / 'projects/pv_pvod_day_ahead/reports/tree_methods_business_day_ahead'
OD = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'same_feature_ols_business_day_ahead'
)
OUT = TD / 'contrast_vs_lgbm.csv'
SEED = 20261222
N_BOOT = 2000


def main() -> None:
    res = pd.read_parquet(TD / 'predictions.parquet')
    ols = pd.read_parquet(OD / 'predictions.parquet')
    res['linear_full14'] = ols['linear_full14'].to_numpy()
    models = ['lgbm_full', 'xgboost_full', 'random_forest_full',
              'linear_full14']
    days = res['day'].astype(str)
    sq = pd.DataFrame({
        m: ((res[m] - res['y']) / res['cap_mw']) ** 2 for m in models
    }).assign(day=days)
    sums = sq.groupby('day').sum()
    counts = res.groupby(days)['y'].size()
    rng = np.random.default_rng(SEED)
    weights = np.zeros((N_BOOT, len(sums)), dtype='float32')
    for i in range(N_BOOT):
        weights[i] = np.bincount(
            rng.integers(0, len(sums), size=len(sums)),
            minlength=len(sums),
        )
    boot = np.sqrt(
        (weights @ sums.to_numpy('float64'))
        / (weights @ counts.to_numpy('float64'))[:, None]
    ) * 100.0
    rows = []
    for m in models[1:]:
        diff = boot[:, models.index(m)] - boot[:, 0]
        rows.append({
            'contrast': f'{m} minus lgbm_full',
            'diff_pp': float(diff.mean()),
            'ci_low_pp': float(np.percentile(diff, 2.5)),
            'ci_high_pp': float(np.percentile(diff, 97.5)),
            'prob_better': float(np.mean(diff < 0)),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
