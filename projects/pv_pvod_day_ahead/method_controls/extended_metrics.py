# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Extended, explicitly-defined metrics for the business-day-ahead result.

All models are scored on the same 104,500 daytime rows.  The original
capacity-normalized nRMSE remains the primary key; this table adds common
secondary views and makes their denominators explicit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / ('projects/pv_pvod_day_ahead/data/'
               'pvod_forecast_predictions_business_day_ahead.parquet')
REPORTS = ROOT / 'projects/pv_pvod_day_ahead/reports'
TREE = REPORTS / ('tree_methods_business_day_ahead/'
                  'predictions.parquet')
OLS = REPORTS / ('same_feature_ols_business_day_ahead/'
                 'predictions.parquet')
P48 = REPORTS / ('history48_business_day_ahead/predictions.parquet')
DLIN = REPORTS / ('dlinear_exog_business_day_ahead/predictions.parquet')
OUT = ROOT / 'projects/pv_pvod_day_ahead/reports/method_metrics_extended.csv'

VALID_BASE = ['lgbm_full', 'lgbm_phys', 'linear_sw_cosz',
              'lgbm_swdown', 'linear_swdown', 'climatology', 'nwp_direct']


def _load() -> tuple[pd.DataFrame, list[str]]:
    base = pd.read_parquet(BASE)
    tree = pd.read_parquet(TREE)
    ols = pd.read_parquet(OLS)
    p48 = pd.read_parquet(P48)
    for frame in (tree, ols, p48):
        if len(frame) != len(base):
            raise ValueError('prediction table length mismatch')
        if not np.allclose(frame['y'].to_numpy(), base['y'].to_numpy()):
            raise ValueError('y mismatch after align')
    data = base.copy()
    for m in ['xgboost_full', 'random_forest_full']:
        data[m] = tree[m].to_numpy()
    data['linear_full14'] = ols['linear_full14'].to_numpy()
    data['lgbm_full_p48'] = p48['lgbm_full_p48'].to_numpy()
    return data, VALID_BASE + ['random_forest_full', 'xgboost_full',
                               'linear_full14', 'lgbm_full_p48']


def _row(group: pd.DataFrame, model: str) -> dict:
    y = group['y'].to_numpy('float64')
    p = group[model].to_numpy('float64')
    err = p - y
    rmse = np.sqrt(np.mean(err ** 2))
    mae = np.mean(np.abs(err))
    mean_y = y.mean()
    cap_rmse = np.sqrt(np.mean((err / group['cap_mw'].to_numpy()) ** 2))
    denom = np.abs(y) + np.abs(p)
    smape = np.divide(
        200 * np.abs(err), denom, out=np.zeros_like(y), where=denom > 0
    ).mean()
    group = group.assign(_e2=err ** 2)
    day = group.groupby(['station', 'day'])['_e2'].mean().pow(0.5)
    caps = group.groupby(['station', 'day'])['cap_mw'].first()
    acc = (100.0 * (1.0 - day / caps)).mean()
    lin = group['linear_sw_cosz'].to_numpy('float64')
    clim = group['climatology'].to_numpy('float64')
    mse = np.mean(err ** 2)
    return {
        'n': len(group), 'rmse_mw': rmse, 'mae_mw': mae,
        'bias_mw': err.mean(), 'r2': 1 - np.sum(err ** 2)
        / np.sum((y - y.mean()) ** 2),
        'nrmse_cap_pct': 100 * cap_rmse,
        'nrmse_mean_pct': 100 * rmse / mean_y,
        'wape_pct': 100 * np.sum(np.abs(err)) / np.sum(np.abs(y)),
        'smape_pct': smape,
        'acc_daymean_pct': acc,
        'pearson_r': np.corrcoef(y, p)[0, 1],
        'skill_vs_linear_sw_cosz_pct': 100 * (1 - mse / np.mean(
            (lin - y) ** 2)),
        'skill_vs_climatology_pct': 100 * (1 - mse / np.mean(
            (clim - y) ** 2)),
    }


def main() -> None:
    data, models = _load()
    rows = [{'model': m, **_row(data, m)} for m in models]
    dl = data.merge(
        pd.read_parquet(DLIN)[
            ['station', 'valid_bjt', 'fold', 'dlinear_exog']
        ],
        on=['station', 'valid_bjt', 'fold'], how='inner',
        validate='one_to_one',
    )
    if len(dl) != 104467:
        raise ValueError(f'DLinear covered rows {len(dl)} != 104467')
    rows.append({'model': 'dlinear_exog', **_row(dl, 'dlinear_exog')})
    out = pd.DataFrame(rows).sort_values('nrmse_cap_pct')
    out.to_csv(OUT, index=False)
    print(out.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
