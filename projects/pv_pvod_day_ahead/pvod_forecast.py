# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-24
# @author yinlb
"""Monthly rolling PV power forecast experiment on public PVOD v5.

Business timing: target day D (00:00-24:00 BJT) is forecast at the business
use time D-1 08:00-09:00 BJT, using the WRF run initialized at D-2 12 UTC
(D-2 20:00 BJT). Reconstructed model-initialization lead is 28-51.75 h
(official Supplementary Note 2 window: +28 to +54 h). At the use time
D-1 08:00 BJT, t-24 h power is not yet observed for most daytime targets,
so persistence and persist-based features are withdrawn and are not
trained, evaluated, or reported. The primary protocol is
`business_day_ahead` (training cutoff at month start - 16 h); `embargo3`
(month start - 72 h) is the conservative sensitivity protocol.

Shared metrics, bootstrap and fold builders live in `core/` and are loaded
by file path without touching `sys.path` (works from any caller cwd).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'config.yaml'

TIME_FEATS = [
    'cosz',
    'hour_sin',
    'hour_cos',
    'doy_sin',
    'doy_cos',
]
NWP_FEATS = [
    'nwp_globalirrad',
    'nwp_directirrad',
    'nwp_temperature',
    'nwp_humidity',
    'nwp_windspeed',
    'nwp_winddirection',
    'nwp_pressure',
]
FULL_FEATS = NWP_FEATS + TIME_FEATS + ['cs_index', 'temp_cell']
LGB_FEATS = {
    'lgbm_swdown': ['nwp_globalirrad'],
    'lgbm_phys': ['nwp_globalirrad', 'cosz'],
    'lgbm_full': FULL_FEATS,
}
MODELS = [
    'lgbm_full',
    'lgbm_phys',
    'lgbm_swdown',
    'linear_sw_cosz',
    'linear_swdown',
    'nwp_direct',
    'climatology',
]
VALID_MODELS = MODELS


def _load_core(stem: str):
    """Load a shared core module by file path without changing sys.path."""
    path = ROOT / 'core' / f'{stem}.py'
    spec = importlib.util.spec_from_file_location(f'core_{stem}', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load core module: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core_metrics = _load_core('metrics')
core_bootstrap = _load_core('bootstrap')
core_folds = _load_core('folds')


def _load_config(path: Path) -> dict:
    """Load YAML and resolve all path entries against the repo root."""
    with Path(path).open(encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    for key, value in cfg['paths'].items():
        cfg['paths'][key] = (ROOT / value).resolve()
    return cfg


def _load_data(cfg: dict) -> pd.DataFrame:
    """Load the prepared PVOD table and keep finite daytime rows."""
    path = cfg['paths']['processed']
    data = pd.read_parquet(path)
    for column in ['valid_bjt', 'day']:
        data[column] = pd.to_datetime(data[column])
    data['month'] = data['month'].astype(str)
    cosz_floor = float(
        np.cos(np.deg2rad(float(cfg['protocol']['daytime_zenith_deg'])))
    )
    data = data[data['cosz'] > cosz_floor].copy()
    data = data[data['y'].notna()].copy()
    numeric = list(dict.fromkeys([
        'y', 'cap_mw', *FULL_FEATS,
    ]))
    data = data[np.isfinite(data[numeric]).all(axis=1)].copy()
    return data.reset_index(drop=True)


def _make_folds(
    data: pd.DataFrame,
    protocol: dict,
    embargo_days: float,
    limit_folds: int,
) -> pd.DataFrame:
    """Build eligible station-month folds and return their metadata."""
    return core_folds.make_folds(data, protocol, embargo_days, limit_folds)


def _basic_metrics(group: pd.DataFrame, model: str) -> dict:
    """Compute common error metrics for one model and one group."""
    return core_metrics.basic_metrics(group, model)


def _grouped_metrics(
    data: pd.DataFrame, keys: list[str]
) -> pd.DataFrame:
    """Compute model metrics by an arbitrary grouping key."""
    return core_metrics.grouped_metrics(
        data, keys, list(MODELS), list(VALID_MODELS)
    )


def _lgb_params(cfg: dict, seed: int) -> dict:
    """Return the fixed LightGBM parameters from the YAML config."""
    tree = cfg['lgbm']
    return {
        'learning_rate': float(tree['learning_rate']),
        'num_leaves': int(tree['num_leaves']),
        'min_child_samples': int(tree['min_child_samples']),
        'subsample': float(tree['subsample']),
        'subsample_freq': int(tree['subsample_freq']),
        'colsample_bytree': float(tree['colsample_bytree']),
        'reg_lambda': float(tree['reg_lambda']),
        'random_state': int(seed),
        'n_jobs': int(tree['n_jobs']),
        'verbosity': -1,
        'force_col_wise': True,
    }


def _fit_lgb(
    train: pd.DataFrame,
    feats: list[str],
    cfg: dict,
    seed: int,
) -> tuple[LGBMRegressor, int]:
    """Fit LightGBM with an internal chronological target-day split."""
    tree = cfg['lgbm']
    best = int(tree['default_estimators'])
    dates = np.sort(train['day'].unique())
    if len(dates) >= 10:
        cut = dates[int(len(dates) * 0.8)]
        fit = train[train['day'] < cut]
        val = train[train['day'] >= cut]
        if len(fit) >= 200 and len(val) >= 100:
            model = LGBMRegressor(
                n_estimators=int(tree['max_estimators']),
                **_lgb_params(cfg, seed),
            )
            model.fit(
                fit[feats],
                fit['y'],
                eval_set=[(val[feats], val['y'])],
                eval_metric='l2',
                callbacks=[lgb.early_stopping(
                    int(tree['early_stopping_rounds']), verbose=False
                )],
            )
            best = max(
                int(tree['min_estimators']),
                int(model.best_iteration_ or tree['default_estimators']),
            )
    final = LGBMRegressor(
        n_estimators=best, **_lgb_params(cfg, seed)
    )
    final.fit(train[feats], train['y'])
    return final, best


def _ols_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feats: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit OLS on train and return clipped predictions for train and test."""
    matrix = np.column_stack([
        np.ones(len(train)),
        train[feats].to_numpy('float64'),
    ])
    coef = np.linalg.lstsq(
        matrix, train['y'].to_numpy('float64'), rcond=None
    )[0]
    train_x = np.column_stack([
        np.ones(len(train)),
        train[feats].to_numpy('float64'),
    ])
    test_x = np.column_stack([
        np.ones(len(test)),
        test[feats].to_numpy('float64'),
    ])
    cap_train = train['cap_mw'].to_numpy('float64')
    cap_test = test['cap_mw'].to_numpy('float64')
    return (
        np.clip(train_x @ coef, 0.0, cap_train),
        np.clip(test_x @ coef, 0.0, cap_test),
    )


def _predict_fold(
    data: pd.DataFrame,
    fold: pd.Series,
    cfg: dict,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit every model for one fold and return test predictions."""
    station = fold['station']
    month = fold['month']
    group = data[data['station'] == station]
    cutoff = pd.Timestamp(fold['cutoff_bjt'])
    train_cut = pd.Timestamp(fold['train_cut_bjt'])
    train = group[group['valid_bjt'] < train_cut]
    test = group[group['month'] == month]
    if (
        len(train) < int(cfg['protocol']['min_train_rows'])
        or len(test) < int(cfg['protocol']['min_test_rows'])
    ):
        raise ValueError(f'empty fold {station} {month}')
    cap = test['cap_mw'].to_numpy('float64')
    pred = {model: np.full(len(test), np.nan) for model in MODELS}
    clim = train.groupby('tod')['y'].mean()
    pred['climatology'] = (
        test['tod'].map(clim).fillna(train['y'].mean())
        .to_numpy('float64')
    )
    pred['nwp_direct'] = np.clip(
        cap * test['nwp_globalirrad'].to_numpy('float64') / 1000.0,
        0.0,
        cap,
    )
    _, lin_sw = _ols_predict(train, test, ['nwp_globalirrad'])
    pred['linear_swdown'] = lin_sw
    _, lin_sw_cosz = _ols_predict(
        train, test, ['nwp_globalirrad', 'cosz']
    )
    pred['linear_sw_cosz'] = lin_sw_cosz
    iterations = {}
    for name, feats in LGB_FEATS.items():
        model, best = _fit_lgb(train, feats, cfg, seed)
        pred[name] = np.clip(
            model.predict(test[feats]), 0.0, cap
        )
        iterations[name] = best
    info = {
        'fold': fold['fold'],
        'station': station,
        'month': month,
        'cutoff_bjt': str(cutoff),
        'train_cut_bjt': str(train_cut),
        'n_train_rows': int(len(train)),
        'n_train_days': int(train['day'].nunique()),
        'n_test_rows': int(len(test)),
        'n_test_days': int(test['day'].nunique()),
        **{f'iter_{name}': int(value)
           for name, value in iterations.items()},
    }
    return pred, info


def _bootstrap(
    res: pd.DataFrame,
    n_boot: int,
    seed: int,
    bases: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired target-day cluster bootstrap for nRMSE and contrasts."""
    return core_bootstrap.paired_bootstrap(
        res, n_boot, seed, list(MODELS), bases=bases
    )


def _resolve_embargo_hours(args: argparse.Namespace, protocol: dict) -> float:
    """Resolve embargo in hours from explicit CLI flags or protocol tag."""
    if args.embargo_hours is not None:
        return float(args.embargo_hours)
    if args.embargo_days is not None:
        return float(args.embargo_days) * 24.0
    if args.tag == 'business_day_ahead':
        return float(protocol['business_embargo_hours'])
    if args.tag.startswith('embargo3'):
        return float(protocol['embargo3_hours'])
    return float(protocol['default_embargo_hours'])


def _prediction_path(cfg: dict, tag: str) -> Path:
    """Return the parquet prediction path for a run tag."""
    path = Path(cfg['paths']['predictions'])
    if tag != 'main':
        path = path.with_name(f'pvod_forecast_predictions_{tag}.parquet')
    return path


def _protocol_role(tag: str, deprecated_tags: list[str]) -> str:
    """Return the declared role label for a run tag."""
    if tag == 'business_day_ahead':
        return 'primary'
    if tag.startswith('embargo3'):
        return 'sensitivity'
    if tag in deprecated_tags:
        return 'withdrawn_diagnostic'
    return 'custom'


def main() -> None:
    """Run the rolling experiment and write metrics and predictions."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--tag', default='business_day_ahead')
    parser.add_argument('--embargo-days', type=float, default=None)
    parser.add_argument('--embargo-hours', type=float, default=None)
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument(
        '--allow-deprecated', action='store_true',
        help='Allow writing to withdrawn diagnostic tags (main/sensitivity)',
    )
    args = parser.parse_args()
    cfg = _load_config(args.config)
    protocol = cfg['protocol']
    deprecated_tags = [str(t) for t in protocol['deprecated_tags']]
    if args.tag in deprecated_tags and not args.allow_deprecated:
        parser.error(
            f"tag '{args.tag}' is a withdrawn leakage diagnostic and is "
            "protected from overwrite; use 'business_day_ahead' or "
            "'embargo3', or pass --allow-deprecated explicitly"
        )
    seed = int(cfg['seed'])
    embargo_hours = _resolve_embargo_hours(args, protocol)
    embargo = embargo_hours / 24.0
    report_dir = Path(cfg['paths']['reports']) / args.tag
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = _prediction_path(cfg, args.tag)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    data = _load_data(cfg)
    folds = _make_folds(
        data, protocol, embargo, args.limit_folds
    )
    folds.to_csv(report_dir / 'fold_summary.csv', index=False)
    print(
        'prepared daytime rows:', len(data),
        'stations:', data['station'].nunique(),
        'folds:', len(folds),
        'embargo_hours:', embargo_hours,
        'role:', _protocol_role(args.tag, deprecated_tags),
        flush=True,
    )

    pred = {model: np.full(len(data), np.nan) for model in MODELS}
    fold_info = []
    for i, (_, fold) in enumerate(folds.iterrows(), start=1):
        started = time.time()
        fold_pred, info = _predict_fold(data, fold, cfg, seed)
        test_index = data.index[
            (data['station'] == fold['station'])
            & (data['month'] == fold['month'])
        ].to_numpy()
        if len(test_index) != len(fold_pred['climatology']):
            raise ValueError(f'index mismatch in {fold["fold"]}')
        for model in MODELS:
            pred[model][test_index] = fold_pred[model]
        info['elapsed_sec'] = round(time.time() - started, 1)
        fold_info.append(info)
        print(
            f'[{i}/{len(folds)}] {fold["fold"]} '
            f'train={info["n_train_rows"]} '
            f'test={info["n_test_rows"]} '
            f'time={info["elapsed_sec"]}s',
            flush=True,
        )

    res = data[[
        'station', 'valid_bjt', 'day', 'month', 'tod', 'y', 'cap_mw',
        'cosz', 'nwp_globalirrad',
    ]].copy()
    for model in MODELS:
        res[model] = pred[model]
    res['fold'] = res['station'] + '_' + res['month']
    res = res.loc[res[MODELS].notna().all(axis=1)].reset_index(drop=True)
    res.to_parquet(predictions_path, index=False)
    folds_out = pd.DataFrame(fold_info)
    folds_out.to_csv(report_dir / 'fold_summary.csv', index=False)

    overall = pd.DataFrame([
        {
            'model': model,
            'lead_safe_valid': model in VALID_MODELS,
            **_basic_metrics(res, model),
        }
        for model in MODELS
    ])
    overall = overall.sort_values('nrmse_cap_pct').reset_index(drop=True)
    overall.to_csv(report_dir / 'metrics_overall.csv', index=False)
    by_station = _grouped_metrics(res, ['station'])
    by_month = _grouped_metrics(res, ['month'])
    by_fold = _grouped_metrics(res, ['fold'])
    by_station.to_csv(report_dir / 'metrics_by_station.csv', index=False)
    by_month.to_csv(report_dir / 'metrics_by_month.csv', index=False)
    by_fold.to_csv(report_dir / 'metrics_by_fold.csv', index=False)

    ci, contrast = _bootstrap(
        res,
        int(protocol['n_bootstrap']),
        int(protocol['bootstrap_seed']),
    )
    ci['nrmse_point'] = ci['model'].map(
        overall.set_index('model')['nrmse_cap_pct']
    )
    ci.to_csv(report_dir / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(report_dir / 'bootstrap_contrast.csv', index=False)

    base = 'linear_sw_cosz'
    wide = by_fold.pivot(
        index='fold', columns='model', values='nrmse_cap_pct'
    )
    wins = []
    for model in VALID_MODELS:
        if model == base:
            continue
        delta = wide[model] - wide[base]
        wins.append({
            'model': model,
            'reference': base,
            'n_folds': int(delta.notna().sum()),
            'n_wins_vs_linear_sw_cosz': int((delta < 0).sum()),
            'mean_delta_pp': float(delta.mean()),
            'median_delta_pp': float(delta.median()),
        })
    pd.DataFrame(wins).to_csv(
        report_dir / 'fold_wins.csv', index=False
    )

    valid_ci = ci[ci['model'].isin(VALID_MODELS)]
    valid_overall = overall[overall['model'].isin(VALID_MODELS)].merge(
        valid_ci[['model', 'ci_low', 'ci_high']], on='model', how='left'
    ).sort_values('nrmse_cap_pct').reset_index(drop=True)
    best_row = valid_overall.iloc[0]
    role = _protocol_role(args.tag, deprecated_tags)
    status = 'valid_lead_safe'
    if role == 'withdrawn_diagnostic':
        status = 'withdrawn_leakage_diagnostic'
    elif role == 'custom':
        status = 'custom_protocol_check_folds_before_citing'
    summary = {
        'tag': args.tag,
        'protocol_role': role,
        'status': status,
        'embargo_days': embargo,
        'embargo_hours': embargo_hours,
        'n_rows': int(len(res)),
        'n_stations': int(res['station'].nunique()),
        'n_folds': int(res['fold'].nunique()),
        'n_target_days': int(res['day'].nunique()),
        'n_train_days_min': int(folds['n_train_days'].min()),
        'n_train_days_max': int(folds['n_train_days'].max()),
        'primary_metric': 'nrmse_cap_pct',
        'best_model': str(best_row['model']),
        'best_nrmse_cap_pct': float(best_row['nrmse_cap_pct']),
        'best_nrmse_ci_low': float(best_row['ci_low']),
        'best_nrmse_ci_high': float(best_row['ci_high']),
        'models': valid_overall.round(4).to_dict(orient='records'),
        'sample_filter_note': (
            'Daytime rows use cosz > cos(85 deg); rows with missing y or '
            'non-finite model features are excluded. No persistence-lag '
            'filter is applied.'
        ),
        'limitation': (
            'NWP initialization lead (28-51.75 h from block alignment; '
            'official window +28 to +54 h) is reconstructed from '
            'Supplementary Note 2 of the 2026 follow-up paper, not an '
            'official per-row issue timestamp. Training uses a fixed '
            'month-start cutoff for all days in the month, which is more '
            'conservative than daily refitting. Exploratory, not '
            'pre-registered.'
        ),
    }
    (report_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8',
    )

    print('\nOVERALL (lead-safe valid models)\n',
          valid_overall.round(3).to_string(index=False))
    print('\nWINS VS LINEAR_SW_COSZ\n',
          pd.DataFrame(wins).round(3).to_string(index=False))
    print('\nCONTRAST (top 15)\n',
          contrast.sort_values('diff_pp').head(15)
          .round(3).to_string(index=False))


if __name__ == '__main__':
    main()
