# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-24
# @author yinlb
"""Larson et al. (2016) NWP least-squares baseline on business_day_ahead.

Implements the paper's GHI-to-PO ordinary least squares model (Eq. 5-7):
    y = w0 + w1 * GHI_nwp + w2 * theta_z_deg
with intercept x0 = 1, GHI from PVOD WRF (nwp_globalirrad) and solar zenith
angle theta_z in degrees (degrees(arccos(cosz))).  Only the single-node
NWP-GHI variant is implemented; TCDC cloud-cover conversion and 100 km
spatial averaging are not reproducible from PVOD's single-station NWP
columns (no TCDC field, no gridded neighbours).  Predictions are clipped
to [0, cap_mw] as a documented protocol adaptation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'projects/pv_pvod_day_ahead/config.yaml'
DEFAULT_OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports/larson_business_day_ahead'
)
SMOKE_OUT = ROOT / 'projects/pv_pvod_day_ahead/logs/smoke_larson'
MODEL = 'larson_ls'


def _load_progress():
    """Load shared progress_bar module without changing sys.path."""
    path = ROOT / 'core/progress_bar.py'
    spec = importlib.util.spec_from_file_location('progress_bar', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


progress_bar = _load_progress()


def _pvc():
    """Load pvod_forecast.py by path without changing sys.path."""
    path = ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py'
    spec = importlib.util.spec_from_file_location('pvod_forecast', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _theta_z_deg(cosz: np.ndarray) -> np.ndarray:
    """Compute solar zenith angle in degrees from cos(zenith)."""
    return np.degrees(np.arccos(np.clip(cosz, -1.0, 1.0)))


def _fit_predict_ols(train: pd.DataFrame, test: pd.DataFrame,
                     clip_cap: bool) -> tuple[np.ndarray, list[float]]:
    """Fit OLS on [1, GHI_nwp, theta_z_deg] and predict test rows."""
    x_train = np.column_stack([
        np.ones(len(train), dtype='float64'),
        train['nwp_globalirrad'].to_numpy('float64'),
        _theta_z_deg(train['cosz'].to_numpy('float64')),
    ])
    x_test = np.column_stack([
        np.ones(len(test), dtype='float64'),
        test['nwp_globalirrad'].to_numpy('float64'),
        _theta_z_deg(test['cosz'].to_numpy('float64')),
    ])
    coef = np.linalg.lstsq(
        x_train, train['y'].to_numpy('float64'), rcond=None,
    )[0]
    pred = x_test @ coef
    if clip_cap:
        pred = np.clip(pred, 0.0, test['cap_mw'].to_numpy('float64'))
    return pred, [float(v) for v in coef]


def _run_fold(data: pd.DataFrame, fold: pd.Series,
              clip_cap: bool) -> tuple[pd.DataFrame, dict]:
    """Fit and predict one station-month fold with cutoff assertion."""
    station = fold['station']
    month = fold['month']
    group = data.loc[data['station'] == station]
    cut = pd.Timestamp(fold['train_cut_bjt'])
    train = group.loc[group['valid_bjt'] < cut].reset_index(drop=True)
    test = group.loc[group['month'] == month].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(f'empty fold {station} {month}')
    if not (train['valid_bjt'] < cut).all():
        raise AssertionError(f'train cutoff violated in {fold["fold"]}')
    started = time.time()
    pred, coef = _fit_predict_ols(train, test, clip_cap)
    out = test[[
        'station', 'valid_bjt', 'day', 'month', 'tod', 'y', 'cap_mw',
    ]].copy()
    out['fold'] = fold['fold']
    out[MODEL] = pred
    info = {
        'fold': fold['fold'],
        'station': station,
        'month': month,
        'train_cut_bjt': str(cut),
        'n_train_rows': int(len(train)),
        'n_test_rows': int(len(test)),
        'n_test_days': int(test['day'].nunique()),
        'coef_intercept': coef[0],
        'coef_ghi': coef[1],
        'coef_theta_z': coef[2],
        'elapsed_sec': round(time.time() - started, 3),
    }
    return out, info


def _metrics_for_models(res: pd.DataFrame, models: list[str],
                        pvc: types.ModuleType) -> tuple:
    """Compute metrics with temporary model-list override restored."""
    original = list(pvc.MODELS)
    pvc.MODELS = models
    try:
        overall = pd.DataFrame([
            {'model': m, **pvc._basic_metrics(res, m)} for m in models
        ]).sort_values('nrmse_cap_pct').reset_index(drop=True)
        by_station = pvc._grouped_metrics(res, ['station'])
        by_month = pvc._grouped_metrics(res, ['month'])
        by_fold = pvc._grouped_metrics(res, ['fold'])
    finally:
        pvc.MODELS = original
    return overall, by_station, by_month, by_fold


def _write_and_verify(outdir: Path, res: pd.DataFrame,
                      folds_out: pd.DataFrame, summary_base: dict,
                      pvc: types.ModuleType, n_boot: int,
                      seed: int) -> None:
    """Write outputs and independently recompute nRMSE from parquet."""
    outdir.mkdir(parents=True, exist_ok=True)
    res.to_parquet(outdir / 'predictions.parquet', index=False)
    folds_out.to_csv(outdir / 'fold_summary.csv', index=False)
    models = [
        m for m in [MODEL] + list(pvc.MODELS) if m in res.columns
    ]
    overall, by_station, by_month, by_fold = _metrics_for_models(
        res, models, pvc,
    )
    overall.to_csv(outdir / 'metrics_overall.csv', index=False)
    by_station.to_csv(outdir / 'metrics_by_station.csv', index=False)
    by_month.to_csv(outdir / 'metrics_by_month.csv', index=False)
    by_fold.to_csv(outdir / 'metrics_by_fold.csv', index=False)

    bases = [
        b for b in ['lgbm_full', 'linear_sw_cosz'] if b in models
    ]
    original = list(pvc.MODELS)
    pvc.MODELS = models
    try:
        ci, contrast = pvc._bootstrap(
            res, n_boot, seed, bases=bases,
        )
    finally:
        pvc.MODELS = original
    ci['nrmse_point'] = ci['model'].map(
        overall.set_index('model')['nrmse_cap_pct'],
    )
    ci.to_csv(outdir / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(outdir / 'bootstrap_contrast.csv', index=False)

    saved = pd.read_parquet(outdir / 'predictions.parquet')
    err = (saved[MODEL] - saved['y']) / saved['cap_mw']
    recomputed = float(100.0 * np.sqrt(np.mean(err.to_numpy() ** 2)))
    reported = float(
        overall.loc[overall['model'] == MODEL, 'nrmse_cap_pct'].iloc[0]
    )
    if abs(recomputed - reported) > 1e-10:
        raise AssertionError(
            f'recompute mismatch {recomputed} vs {reported}',
        )
    summary = dict(summary_base)
    summary['metrics_overall_point'] = {
        str(r['model']): float(r['nrmse_cap_pct'])
        for _, r in overall.iterrows()
    }
    summary['verification'] = {
        'recomputed_nrmse_from_parquet': recomputed,
        'matches_metrics_csv': True,
        'n_rows_read_back': int(len(saved)),
        'n_folds_read_back': int(saved['fold'].nunique()),
    }
    (outdir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8',
    )
    print('\nOVERALL\n', overall.round(4).to_string(index=False), flush=True)
    print(
        f'[larson_ls] nRMSE_cap={reported:.4f}% '
        f'(parquet recompute={recomputed:.4f}%)',
        flush=True,
    )


def main() -> None:
    """Run Larson baseline over smoke or full frozen folds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit-folds', type=int, default=0,
                        help='0 = full 87 folds; >0 = smoke fold count')
    parser.add_argument('--no-clip', action='store_true',
                        help='disable [0, cap_mw] clipping')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    outdir = args.out_dir
    if args.limit_folds > 0 and outdir == DEFAULT_OUT:
        outdir = SMOKE_OUT
    if (
        outdir.exists() and any(outdir.iterdir()) and not args.overwrite
    ):
        parser.error(f'output directory is not empty: {outdir}')

    started_all = time.time()
    pvc = _pvc()
    cfg = pvc._load_config(args.config)
    data = pvc._load_data(cfg)
    folds = pd.read_csv(
        ROOT / 'projects/pv_pvod_day_ahead/reports'
        / 'business_day_ahead/fold_summary.csv',
    )
    if args.limit_folds > 0:
        folds = folds.head(args.limit_folds).copy()
    clip_cap = not args.no_clip
    print(
        f'[A1 Larson] folds={len(folds)} clip={clip_cap} out={outdir}',
        flush=True,
    )

    parts, info_rows = [], []
    items = [row for _, row in folds.iterrows()]
    for fold in progress_bar.wrap_iter(
        items, total=len(folds), desc='A1-larson',
    ):
        part, info = _run_fold(data, fold, clip_cap)
        parts.append(part)
        info_rows.append(info)
    new = pd.concat(parts, ignore_index=True)
    folds_out = pd.DataFrame(info_rows)

    if args.limit_folds == 0:
        base = pd.read_parquet(pvc._prediction_path(
            cfg, 'business_day_ahead',
        ))
        if 'fold' not in base.columns:
            base = base.merge(
                folds[['station', 'month', 'fold']],
                on=['station', 'month'], how='left', validate='many_to_one',
            )
        merged = base.merge(
            new[['station', 'valid_bjt', MODEL]],
            on=['station', 'valid_bjt'], how='left', validate='one_to_one',
        )
        if len(merged) != 105083 or merged[MODEL].isna().any():
            raise AssertionError(
                f'full prediction coverage failed: {len(merged)} rows',
            )
        for col in ['y', 'cap_mw']:
            if col in new.columns and col in base.columns:
                check = base[['station', 'valid_bjt', col]].merge(
                    new[['station', 'valid_bjt', col]],
                    on=['station', 'valid_bjt'], suffixes=('_b', '_n'),
                )
                if not np.allclose(
                    check[f'{col}_b'], check[f'{col}_n'], atol=1e-9,
                ):
                    raise AssertionError(f'{col} mismatch vs primary')
        res = merged
    else:
        res = new

    summary_base = {
        'method': MODEL,
        'role': 'field_baseline',
        'paper': (
            'Larson et al. (2016), Day-ahead forecasting of solar power '
            'output from photovoltaic plants in the American Southwest, '
            'Renewable Energy 91:11-20, doi:10.1016/j.renene.2016.01.039'
        ),
        'implementation': (
            'OLS [1, nwp_globalirrad, theta_z_deg] per station-month fold '
            'on business_day_ahead; no tuning, deterministic'
        ),
        'protocol': 'business_day_ahead',
        'parameters': {
            'features': ['nwp_globalirrad', 'theta_z_deg'],
            'intercept': True,
            'theta_z_unit': 'degrees',
            'clip_to_cap': clip_cap,
        },
        'limit_folds': int(args.limit_folds),
        'n_rows': int(len(res)),
        'n_folds': int(res['fold'].nunique()) if 'fold' in res else 0,
        'n_stations': int(res['station'].nunique()),
        'n_target_days': int(res['day'].nunique()),
        'elapsed_total_sec': round(time.time() - started_all, 2),
        'deviation_notes': [
            'Only the naive single-node NWP-GHI OLS variant is implemented; '
            'TCDC cloud-cover conversion (Eq. 2) and 100 km spatial '
            'averaging require NWP TCDC and gridded fields absent in PVOD.',
            'Original hourly-averaged targets and odd/even-month split '
            'are replaced by 15-min business_day_ahead folds and train_cut.',
            'Original skill uses t-24h persistence, which is illegal at '
            'D-1 08:00 BJT for most daytime targets; skill is not reported.',
            'Predictions are clipped to [0, cap_mw] to match the seven '
            'reference models and AnEn; paper reports no such clipping.',
            'Original paper Eq.13 nRMSE uses mean(y); here main metric is '
            'capacity-normalized nrmse_cap_pct.',
        ],
    }
    _write_and_verify(
        outdir, res, folds_out, summary_base, pvc,
        int(cfg['protocol']['n_bootstrap']),
        int(cfg['protocol']['bootstrap_seed']),
    )
    print(f'[A1 Larson] wrote {outdir}', flush=True)


if __name__ == '__main__':
    main()
