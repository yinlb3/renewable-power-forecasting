# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Assemble the unified business_day_ahead method benchmark table."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PREPARE = ROOT / 'projects/pv_pvod_day_ahead/reports'
OUTFILE = PREPARE / 'method_benchmark.csv'
COLS = ['method', 'protocol', 'n', 'nrmse_cap_pct', 'ci_low', 'ci_high',
        'mae_mw', 'bias_mw', 'r2', 'n_folds', 'code_commit', 'seed',
        'notes']


def _pvc():
    p = ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py'
    spec = importlib.util.spec_from_file_location('pvod_forecast', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _add_base(rows: list[dict], n_folds: int) -> None:
    base = pd.read_csv(
        PREPARE / 'lead_analysis/valid_overall_business_day_ahead.csv'
    )
    for r in base.itertuples(index=False):
        rows.append({
            'method': r.model, 'protocol': 'business_day_ahead', 'n': r.n,
            'nrmse_cap_pct': r.nrmse_cap_pct, 'ci_low': r.ci_low,
            'ci_high': r.ci_high, 'mae_mw': r.mae_mw, 'bias_mw': r.bias_mw,
            'r2': r.r2, 'n_folds': n_folds, 'code_commit': '',
            'seed': 20261222,
            'notes': 'existing NWP-only baseline; 14 full features or '
                     'simpler linear/NWP (not a field-paper baseline)',
        })


def main() -> None:
    n_folds = int(len(pd.read_csv(
        PREPARE / 'business_day_ahead/fold_summary.csv'
    )))
    rows = []
    _add_base(rows, n_folds)

    # XGBoost / Random Forest (generic method controls, one seed).
    td = PREPARE / 'tree_methods_business_day_ahead'
    met = pd.read_csv(td / 'metrics_overall.csv')
    ci = pd.read_csv(td / 'bootstrap_nrmse.csv').set_index('model')
    for r in met.itertuples(index=False):
        rows.append({
            'method': r.model, 'protocol': 'business_day_ahead', 'n': r.n,
            'nrmse_cap_pct': r.nrmse_cap_pct,
            'ci_low': ci.loc[r.model, 'ci_low'],
            'ci_high': ci.loc[r.model, 'ci_high'],
            'mae_mw': r.mae_mw, 'bias_mw': r.bias_mw, 'r2': r.r2,
            'n_folds': n_folds,
            'code_commit': '59566b5ddd6' if 'xgboost' in r.model
                           else '3426b1c6a974',
            'seed': 20261222,
            'notes': 'method control (generic ML, not field baseline); '
                     'same 14 features as lgbm_full; fixed typical '
                     'parameters, one seed',
        })

    # Same-feature OLS ablation (post-hoc diagnostic).
    od = PREPARE / 'same_feature_ols_business_day_ahead'
    omet = pd.read_csv(od / 'metrics_overall.csv')
    omet = omet[omet['model'] == 'linear_full14']
    ores = pd.read_parquet(od / 'predictions.parquet')
    pvc = _pvc()
    pvc.MODELS = list(pvc.MODELS) + ['linear_full14']
    oci, _ = pvc._bootstrap(
        ores, int(2000), 20261222
    )
    oci = oci.set_index('model').loc['linear_full14']
    for r in omet.itertuples(index=False):
        rows.append({
            'method': r.model, 'protocol': 'business_day_ahead', 'n': r.n,
            'nrmse_cap_pct': r.nrmse_cap_pct,
            'ci_low': oci['ci_low'], 'ci_high': oci['ci_high'],
            'mae_mw': r.mae_mw, 'bias_mw': r.bias_mw, 'r2': r.r2,
            'n_folds': n_folds, 'code_commit': '', 'seed': 20261222,
            'notes': 'same 14 features as lgbm_full; OLS; '
                     'same-feature diagnostic, post-hoc',
        })

    # DLinear exogenous adaptation (n=104467 daytime rows covered after
    # dropping one station-day that lacks 09:15 and has 33 daytime rows).
    dlin = pd.read_parquet(
        PREPARE / 'dlinear_exog_business_day_ahead/predictions.parquet'
    )[['station', 'valid_bjt', 'fold', 'dlinear_exog']]
    base = pd.read_parquet(
        ROOT / 'projects/pv_pvod_day_ahead/data/'
        'pvod_forecast_predictions_business_day_ahead.parquet'
    )
    dl = base.merge(dlin, on=['station', 'valid_bjt', 'fold'],
                    how='inner', validate='one_to_one')
    if 'dlinear_exog' not in pvc.MODELS:
        pvc.MODELS = list(pvc.MODELS) + ['dlinear_exog']
    dci, _ = pvc._bootstrap(
        dl, int(2000), 20261222,
    )
    dci = dci.set_index('model').loc['dlinear_exog']
    dm = pvc._basic_metrics(dl, 'dlinear_exog')
    rows.append({
        'method': 'dlinear_exog', 'protocol': 'business_day_ahead',
        'n': int(dm['n']), 'nrmse_cap_pct': dm['nrmse_cap_pct'],
        'ci_low': float(dci['ci_low']), 'ci_high': float(dci['ci_high']),
        'mae_mw': dm['mae_mw'], 'bias_mw': dm['bias_mw'],
        'r2': dm['r2'], 'n_folds': n_folds,
        'code_commit': '0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6',
        'seed': 20261222,
        'notes': 'method control adaptation (not original univariate '
                 f'setting); {int(dm["n"])} daytime rows (1 partial '
                 'station-day dropped); 100 epochs',
    })

    # Exploratory post-hoc single-factor variant (t-48h measured power).
    p48_df = pd.read_parquet(
        PREPARE / 'history48_business_day_ahead/predictions.parquet',
        columns=['station', 'valid_bjt', 'fold', 'lgbm_full_p48'],
    )
    pr = base.merge(
        p48_df, on=['station', 'valid_bjt', 'fold'],
        how='inner', validate='one_to_one',
    )
    if len(pr) != len(base):
        raise ValueError(f'p48 aligned rows {len(pr)} != {len(base)}')
    if 'lgbm_full_p48' not in pvc.MODELS:
        pvc.MODELS = list(pvc.MODELS) + ['lgbm_full_p48']
    pci, _ = pvc._bootstrap(pr, int(2000), 20261222)
    pci = pci.set_index('model').loc['lgbm_full_p48']
    pm = pvc._basic_metrics(pr, 'lgbm_full_p48')
    rows.append({
        'method': 'lgbm_full_p48', 'protocol': 'business_day_ahead',
        'n': int(pm['n']), 'nrmse_cap_pct': pm['nrmse_cap_pct'],
        'ci_low': float(pci['ci_low']),
        'ci_high': float(pci['ci_high']),
        'mae_mw': pm['mae_mw'], 'bias_mw': pm['bias_mw'],
        'r2': pm['r2'], 'n_folds': n_folds, 'code_commit': '',
        'seed': 20261222,
        'notes': 'exploratory post-hoc variant: lgbm_full + '
                 'persist48=t-48h; not a field baseline; not '
                 'independently validated',
    })
    out = pd.DataFrame(rows, columns=COLS)
    out = out.sort_values('nrmse_cap_pct').reset_index(drop=True)
    out.to_csv(OUTFILE, index=False)
    print(out.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
