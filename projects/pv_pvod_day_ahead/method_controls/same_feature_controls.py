# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-24
# @author yinlb
"""Add the missing same-feature linear control for lgbm_full.

The report compares lgbm_full (14 features) with linear_sw_cosz (2 features).
This script adds OLS on the same 14 features, on the exact business-day-ahead
87 folds, so the contrast is no longer confounded with feature count.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'projects/pv_pvod_day_ahead/config.yaml'
PRED = (
    ROOT / 'projects/pv_pvod_day_ahead/data'
    / 'pvod_forecast_predictions_business_day_ahead.parquet'
)
FOLDS = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'business_day_ahead/fold_summary.csv'
)
OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'same_feature_ols_business_day_ahead'
)


def _pvc():
    path = ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py'
    spec = importlib.util.spec_from_file_location('pvod_forecast', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ci(res: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Day-block bootstrap CI and key contrasts for new linear_full14."""
    pairs = [
        ('linear_full14', 'linear_sw_cosz'),
        ('linear_full14', 'linear_swdown'),
        ('lgbm_full', 'linear_full14'),
        ('lgbm_phys', 'linear_full14'),
    ]
    models = sorted({m for p in pairs for m in p})
    frame = res.copy()
    frame['day'] = frame['day'].astype(str)
    sq = {
        m: ((frame[m] - frame['y']) / frame['cap_mw']) ** 2
        for m in models
    }
    sums = pd.DataFrame(sq).assign(day=frame['day']).groupby('day').sum()
    counts = frame.groupby('day')['y'].size()
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot, len(sums)), dtype='float32')
    for i in range(n_boot):
        weights[i] = np.bincount(
            rng.integers(0, len(sums), size=len(sums)),
            minlength=len(sums),
        )
    boot = np.sqrt(
        (weights @ sums.to_numpy('float64'))
        / (weights @ counts.to_numpy('float64'))[:, None]
    ) * 100.0
    rows = []
    for a, b in pairs:
        diff = boot[:, models.index(a)] - boot[:, models.index(b)]
        rows.append({
            'contrast': f'{a} minus {b}',
            'diff_pp': float(diff.mean()),
            'ci_low_pp': float(np.percentile(diff, 2.5)),
            'ci_high_pp': float(np.percentile(diff, 97.5)),
            'prob_better': float(np.mean(diff < 0)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Fit OLS on FULL_FEATS for every fold and score identically."""
    pvc = _pvc()
    cfg = pvc._load_config(DEFAULT_CONFIG)
    data = pvc._load_data(cfg)
    folds = pd.read_csv(FOLDS)
    base = pd.read_parquet(PRED)
    parts = []
    for i, fold in enumerate(folds.itertuples(index=False), 1):
        group = data[data['station'] == fold.station]
        train = group[group['valid_bjt'] < pd.Timestamp(fold.train_cut_bjt)]
        test = group[group['month'] == fold.month].copy().reset_index(drop=True)
        _, pred = pvc._ols_predict(train, test, pvc.FULL_FEATS)
        test['linear_full14'] = pred
        test['fold'] = fold.fold
        parts.append(test[['fold', 'station', 'valid_bjt',
                           'linear_full14']])
        if i == 1 or i % 20 == 0:
            print(f'{i}/{len(folds)} folds done', flush=True)
    pred = pd.concat(parts, ignore_index=True)
    merged = base[['station', 'valid_bjt', 'fold']].merge(
        pred, on=['station', 'valid_bjt', 'fold'], how='inner',
        validate='one_to_one',
    )
    if len(merged) != len(base):
        raise ValueError((len(merged), len(base)))
    res = base.copy()
    res['linear_full14'] = merged['linear_full14'].to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT / 'predictions.parquet', index=False)
    metrics = pd.DataFrame([
        {'model': m, **pvc._basic_metrics(res, m)}
        for m in ['linear_full14', 'lgbm_full']
    ])
    metrics.to_csv(OUT / 'metrics_overall.csv', index=False)
    contrasts = _ci(res, int(cfg['protocol']['n_bootstrap']),
                    int(cfg['protocol']['bootstrap_seed']))
    contrasts.to_csv(OUT / 'bootstrap_contrast.csv', index=False)
    print(metrics.round(3).to_string(index=False))
    print(contrasts.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
