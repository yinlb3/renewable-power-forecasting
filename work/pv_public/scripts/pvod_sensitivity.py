# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Legacy sensitivity checks for the old no-embargo main predictions.

These predictions use t-24 h power as a feature, which is not known at
the documented 28-54 h PVOD issue time. The output is retained only as
a leakage diagnostic. The lead-safe sensitivity lives in pvod_lead.py.
No model is refitted because each station has its own model; dropping a
whole station leaves the remaining predictions unchanged. Also reports
month-level paired differences and two target-quality sensitivities.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'
FORECAST_PATH = Path(__file__).with_name('pvod_forecast.py')


def _load_forecast_module():
    """Load the sibling experiment module without changing sys.path."""
    spec = importlib.util.spec_from_file_location(
        'pvod_forecast', FORECAST_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError('cannot load pvod_forecast.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_config(path: Path) -> dict:
    """Load YAML and resolve all path entries against the repo root."""
    with Path(path).open(encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    for key, value in cfg['paths'].items():
        cfg['paths'][key] = (ROOT / value).resolve()
    return cfg


def main() -> None:
    """Write station-subset, over-capacity and month-delta tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--tag', default='main')
    args = parser.parse_args()
    cfg = _load_config(args.config)
    pvc = _load_forecast_module()
    predictions_path = Path(cfg['paths']['predictions'])
    if args.tag != 'main':
        predictions_path = predictions_path.with_name(
            f'pvod_forecast_predictions_{args.tag}.parquet'
        )
    res = pd.read_parquet(predictions_path)
    report = Path(cfg['paths']['reports']) / 'sensitivity'
    report.mkdir(parents=True, exist_ok=True)
    sens = cfg['sensitivity']
    outlier = str(sens['outlier_station'])
    short = list(sens['short_stations'])

    # 1. Station subsets. Models are per-station, so no refitting is
    # needed: removing a station only removes its evaluation rows.
    subsets = {
        'all': res,
        'drop_outlier_station': res[res['station'] != outlier],
        'drop_short_stations': res[~res['station'].isin(short)],
        'drop_outlier_and_short': res[
            (~res['station'].isin(short)) & (res['station'] != outlier)
        ],
    }
    subset_rows = []
    for name, part in subsets.items():
        for model in pvc.MODELS:
            row = {
                'subset': name,
                'model': model,
                'n_stations': int(part['station'].nunique()),
                'n_folds': int(part['fold'].nunique()),
                **pvc._basic_metrics(part, model),
            }
            subset_rows.append(row)
    subset_df = pd.DataFrame(subset_rows)
    persist = subset_df[subset_df['model'] == 'persistence'].set_index(
        'subset'
    )['nrmse_cap_pct']
    subset_df['skill_vs_persist_pct'] = 100.0 * (
        1.0 - subset_df['nrmse_cap_pct']
        / subset_df['subset'].map(persist)
    )
    subset_df.to_csv(report / 'subset_overall.csv', index=False)

    # 2. Paired target-day bootstrap for the declared model contrasts.
    boot_rows = []
    targets = {
        f'{model} minus {base}'
        for base in ['linear_sw_persist', 'persistence']
        for model in sens['contrast_models']
    }
    for name, part in subsets.items():
        _, contrast = pvc._bootstrap(
            part,
            int(cfg['protocol']['n_bootstrap']),
            int(cfg['protocol']['bootstrap_seed']),
            bases=['linear_sw_persist', 'persistence'],
        )
        keep = contrast[contrast['contrast'].isin(targets)].copy()
        keep.insert(0, 'subset', name)
        boot_rows.append(keep)
    subset_boot = pd.concat(boot_rows, ignore_index=True)
    subset_boot['sig_at_95'] = (
        (subset_boot['ci_low_pp'] > 0.0)
        | (subset_boot['ci_high_pp'] < 0.0)
    )
    subset_boot.to_csv(
        report / 'subset_bootstrap_contrast.csv', index=False
    )

    # 3. Over-capacity readings at station04 and their treatment.
    over = res['y'] > res['cap_mw']
    clipped = res.copy()
    clipped['y'] = clipped['y'].clip(upper=clipped['cap_mw'])
    treatments = {
        'as_is': res,
        'drop_overcap_rows': res[~over],
        'clip_y_to_cap': clipped,
    }
    quality_rows = []
    for name, part in treatments.items():
        for model in pvc.MODELS:
            quality_rows.append({
                'treatment': name,
                'model': model,
                'n_rows': int(len(part)),
                'n_overcap_rows': int(over.sum())
                if name == 'as_is' else 0,
                **pvc._basic_metrics(part, model),
            })
    pd.DataFrame(quality_rows).to_csv(
        report / 'overcap_handling.csv', index=False
    )
    counts = pd.DataFrame([
        {'treatment': name, 'n_rows': int(len(part)),
         'n_stations': int(part['station'].nunique()),
         'n_folds': int(part['fold'].nunique())}
        for name, part in treatments.items()
    ])
    counts.to_csv(report / 'overcap_handling_counts.csv', index=False)

    # 4. Month-level paired fold deltas for the main models.
    fold = pd.read_csv(
        Path(cfg['paths']['reports']) / args.tag / 'metrics_by_fold.csv'
    ).pivot(index='fold', columns='model', values='nrmse_cap_pct')
    fold['month'] = fold.index.str.split('_').str[1]
    month_rows = []
    for model in ['lgbm_full', 'lgbm_resid', 'lgbm_persist']:
        delta = fold[model] - fold['linear_sw_persist']
        grouped = delta.groupby(fold['month'])
        for month, values in grouped:
            month_rows.append({
                'model': model,
                'month': month,
                'n_folds': int(values.size),
                'n_wins': int((values < 0).sum()),
                'mean_delta_pp': float(values.mean()),
                'median_delta_pp': float(values.median()),
            })
    pd.DataFrame(month_rows).to_csv(
        report / 'month_fold_delta.csv', index=False
    )
    print(subset_df.pivot(
        index='subset', columns='model', values='nrmse_cap_pct'
    ).round(2).to_string())
    print('\n', subset_boot.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
