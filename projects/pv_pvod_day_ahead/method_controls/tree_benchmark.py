# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-24
# @author yinlb
"""XGBoost and Random Forest on the PVOD business day-ahead folds.

Both use the exact 14 features of lgbm_full and the 87 fold definitions in
reports/business_day_ahead/fold_summary.csv.  The point is a high-cited
classical-method comparison under the same information set, not new
feature engineering.  Parameters are typical defaults, not tuned on test.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'projects/pv_pvod_day_ahead/config.yaml'
METHOD_DIR = Path(__file__).resolve().parent
DOWNSTREAM = ROOT / 'projects/pv_pvod_day_ahead/reports/business_day_ahead'
PRED = (
    ROOT / 'projects/pv_pvod_day_ahead/data'
    / 'pvod_forecast_predictions_business_day_ahead.parquet'
)
OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'tree_methods_business_day_ahead'
)
NEW = ['xgboost_full', 'random_forest_full']


def _pvc():
    """Load the sibling forecast script without changing sys.path."""
    path = ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py'
    spec = importlib.util.spec_from_file_location('pvod_forecast', path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _xgb(seed: int) -> xgb.XGBRegressor:
    """A typical, pre-specified XGBoost configuration."""
    return xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, tree_method='hist', n_jobs=8,
        random_state=seed, eval_metric='rmse',
    )


def _rf(seed: int) -> RandomForestRegressor:
    """A typical, pre-specified Random Forest configuration."""
    return RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, max_features=1.0,
        n_jobs=1, random_state=seed,
    )


def main() -> None:
    """Fit all folds, align to the published prediction table, score."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20261222)
    args = parser.parse_args()
    pvc = _pvc()
    cfg = pvc._load_config(args.config)
    data = pvc._load_data(cfg)
    folds = pd.read_csv(DOWNSTREAM / 'fold_summary.csv')
    if args.limit_folds:
        folds = folds.head(args.limit_folds).copy()
    base = pd.read_parquet(PRED)
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, fold in enumerate(folds.itertuples(index=False), 1):
        group = data[data['station'] == fold.station]
        train = group[group['valid_bjt'] < pd.Timestamp(fold.train_cut_bjt)]
        test = group[group['month'] == fold.month].copy().reset_index(drop=True)
        if (len(train) != int(fold.n_train_rows)
                or len(test) != int(fold.n_test_rows)):
            raise ValueError(
                f'fold count mismatch {fold.fold}: '
                f'{len(train)}/{fold.n_train_rows} '
                f'{len(test)}/{fold.n_test_rows}'
            )
        xgb_model = _xgb(args.seed)
        xgb_model.fit(train[pvc.FULL_FEATS], train['y'])
        rf_model = _rf(args.seed)
        rf_model.fit(train[pvc.FULL_FEATS], train['y'])
        cap = test['cap_mw'].to_numpy('float64')
        test['xgboost_full'] = np.clip(
            xgb_model.predict(test[pvc.FULL_FEATS]), 0.0, cap
        )
        test['random_forest_full'] = np.clip(
            rf_model.predict(test[pvc.FULL_FEATS]), 0.0, cap
        )
        test['fold'] = fold.fold
        test['seed'] = args.seed
        parts.append(test[['fold', 'station', 'valid_bjt', 'y',
                           'cap_mw', 'day', *NEW]])
        if i == 1 or i % 10 == 0:
            print(f'{i}/{len(folds)} folds done', flush=True)
    pred = pd.concat(parts, ignore_index=True)
    if args.limit_folds:
        print('limited run; no scoring output written')
        return
    # Align exactly to the base prediction table (fold labels and rows).
    keep = base[['station', 'valid_bjt', 'fold', 'y', 'cap_mw', 'day']]
    merged = keep.merge(
        pred[['station', 'valid_bjt', 'fold', *NEW]],
        on=['station', 'valid_bjt', 'fold'], how='inner',
        validate='one_to_one',
    )
    if len(merged) != len(base):
        raise ValueError(f'aligned rows {len(merged)} != {len(base)}')
    if not np.allclose(merged['y'].to_numpy(), base['y'].to_numpy()):
        raise ValueError('y differs after alignment')
    res = base.copy()
    res[['xgboost_full', 'random_forest_full']] = (
        merged[['xgboost_full', 'random_forest_full']].to_numpy()
    )
    res.to_parquet(OUT / 'predictions.parquet', index=False)

    # Metrics use the exact same function as the main experiment.
    rows = []
    for model in NEW:
        m = pvc._basic_metrics(res, model)
        rows.append({'model': model, **m})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / 'metrics_overall.csv', index=False)

    old = list(pvc.MODELS)
    pvc.MODELS = old + NEW
    ci, contrast = pvc._bootstrap(res, int(cfg['protocol']['n_bootstrap']),
                                  int(cfg['protocol']['bootstrap_seed']))
    ci.to_csv(OUT / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(OUT / 'bootstrap_contrast.csv', index=False)
    valid_keep = ['linear_sw_cosz', 'linear_swdown', 'lgbm_full']
    print(metrics.round(4).to_string(index=False))
    print('\nselected contrasts vs existing baselines:')
    c = contrast[contrast['contrast'].str.startswith(tuple(NEW))]
    c = c[c['contrast'].str.contains('lgbm|linear_sw_')]
    print(c.round(3).to_string(index=False))
    (OUT / 'README.txt').write_text(
        f'seed={args.seed}; folds={len(folds)}; rows={len(res)}\n'
        'XGBoost/RF use pvc.FULL_FEATS; no persistent history feature.\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
