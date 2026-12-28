# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-24
# @author yinlb
"""Post-hoc exploratory check: add legally available y(t-48h).

For a target timestamp t on day D, t-48 h falls on day D-2 at the same
time of day, which is more than 24 h before the D-1 08:00 BJT business
use time and therefore always observed. Keep every other aspect of
lgbm_full unchanged and add this single feature, on the same 87 folds.
Exploratory observation only: not a field-paper baseline and not an
independently validated improvement.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'projects/pv_pvod_day_ahead/config.yaml'
PRED = ROOT / ('projects/pv_pvod_day_ahead/data/'
               'pvod_forecast_predictions_business_day_ahead.parquet')
FOLDS = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'business_day_ahead/fold_summary.csv'
)
OUT = ROOT / 'projects/pv_pvod_day_ahead/reports/history48_business_day_ahead'


def _pvc():
    path = ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py'
    spec = importlib.util.spec_from_file_location('pvod_forecast', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ci(res: pd.DataFrame, model: str) -> tuple[float, float]:
    """Day-block bootstrap CI for one model (same seed as main)."""
    days = res['day'].astype(str)
    sq = pd.DataFrame({
        'm': ((res[model] - res['y']) / res['cap_mw']) ** 2
    }).assign(day=days).groupby('day').sum()
    counts = res.groupby(days)['y'].size()
    rng = np.random.default_rng(20261222)
    w = np.zeros((2000, len(sq)), dtype='float32')
    for i in range(2000):
        w[i] = np.bincount(rng.integers(0, len(sq), size=len(sq)),
                           minlength=len(sq))
    b = np.sqrt((w @ sq['m'].to_numpy('float64'))
                / (w @ counts.to_numpy('float64'))) * 100.0
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main() -> None:
    """Build persist48 from the un-filtered table, fit per fold, score."""
    pvc = _pvc()
    cfg = pvc._load_config(DEFAULT_CONFIG)
    data = pvc._load_data(cfg)
    full = pd.read_parquet(cfg['paths']['processed'])
    full['valid_bjt'] = pd.to_datetime(full['valid_bjt'])
    full = full.sort_values(['station', 'valid_bjt'])
    grid_parts = []
    for station, frame in full.groupby('station'):
        frame = frame.set_index('valid_bjt')
        grid = pd.date_range(
            frame.index.min(), frame.index.max(), freq='15min'
        )
        y_grid = frame['y'].reindex(grid)
        lag = y_grid.shift(192).ffill()
        grid_parts.append(pd.DataFrame({
            'station': station, 'valid_bjt': grid,
            'persist48': lag.to_numpy('float64'),
        }))
    src = pd.concat(grid_parts, ignore_index=True)
    data = data.merge(src, on=['station', 'valid_bjt'],
                      how='left', validate='one_to_one')
    print('persist48 missing', int(data['persist48'].isna().sum()))
    # LightGBM handles NaN natively; keep all rows for a strict
    # one-feature change with the same training sample as lgbm_full.
    folds = pd.read_csv(FOLDS)
    base = pd.read_parquet(PRED)
    parts = []
    feats = pvc.FULL_FEATS + ['persist48']
    for i, fold in enumerate(folds.itertuples(index=False), 1):
        group = data[data['station'] == fold.station]
        train = group[group['valid_bjt'] < pd.Timestamp(fold.train_cut_bjt)]
        test = group[group['month'] == fold.month].copy().reset_index(drop=True)
        model, best = pvc._fit_lgb(train, feats, cfg, 20261222)
        cap = test['cap_mw'].to_numpy('float64')
        test['lgbm_full_p48'] = np.clip(
            model.predict(test[feats]), 0.0, cap
        )
        test['fold'] = fold.fold
        parts.append(test[['fold', 'station', 'valid_bjt',
                           'lgbm_full_p48']])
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
    res['lgbm_full_p48'] = merged['lgbm_full_p48'].to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT / 'predictions.parquet', index=False)
    m = {'model': 'lgbm_full_p48', **pvc._basic_metrics(res, 'lgbm_full_p48')}
    metrics = pd.DataFrame([m])
    metrics.to_csv(OUT / 'metrics_overall.csv', index=False)
    lo, hi = _ci(res, 'lgbm_full_p48')
    metrics['ci_low'] = lo
    metrics['ci_high'] = hi
    metrics.to_csv(OUT / 'metrics_overall.csv', index=False)
    print(metrics.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
