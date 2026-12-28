# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-24
# @author yinlb
"""Rerun XGBoost/RF (3 seeds) and OLS14 on the 105,083-row frame.

Method controls only (not field baselines).  Hyperparameters are copied
unchanged from tree_benchmark.py and pvc._ols_predict; Random Forest uses
n_jobs=8 instead of 1 only to use the allowed CPU threads (same model
math for fixed random_state).  Outputs go to a NEW directory by default
so historical reports are never overwritten.  A wall-time budget stops
gracefully with diagnostics saved under git-ignored logs/ if exceeded.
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
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'projects/pv_pvod_day_ahead/config.yaml'
DEFAULT_OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports/method_controls_105083'
)
PARTIAL_LOG_DIR = (
    ROOT / 'projects/pv_pvod_day_ahead/logs/control_rerun_partial'
)
XGB_COL = 'xgboost_full'
RF_COL = 'random_forest_full'
OLS_COL = 'linear_full14'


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


def _load_module(name: str, path: Path):
    """Load a local script by file path without touching sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _models(pvc: types.ModuleType, tb: types.ModuleType,
            seed: int) -> tuple:
    """Build XGB and RF with pre-specified hyperparameters."""
    xgb_m = tb._xgb(seed)
    rf_params = dict(
        n_estimators=200, min_samples_leaf=2, max_features=1.0,
        n_jobs=8, random_state=seed,
    )
    rf_m = RandomForestRegressor(**rf_params)
    return xgb_m, rf_m


def _fit_fold(data: pd.DataFrame, fold: object,
              pvc: types.ModuleType, tb: types.ModuleType,
              seeds: list[int],
              compute_tree: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fit one fold for OLS14 and (optionally) all seeds of XGB and RF."""
    group = data.loc[data['station'] == fold.station]
    cut = pd.Timestamp(fold.train_cut_bjt)
    train = group.loc[group['valid_bjt'] < cut].reset_index(drop=True)
    test = group.loc[group['month'] == fold.month].copy().reset_index(
        drop=True,
    )
    if (
        len(train) != int(fold.n_train_rows)
        or len(test) != int(fold.n_test_rows)
    ):
        raise AssertionError(
            f'fold row mismatch {fold.fold}: '
            f'{len(train)}/{fold.n_train_rows} vs '
            f'{len(test)}/{fold.n_test_rows}',
        )
    started = time.time()
    cap = test['cap_mw'].to_numpy('float64')
    _, pred_ols = pvc._ols_predict(train, test, pvc.FULL_FEATS)
    out = pd.DataFrame({
        'station': test['station'],
        'valid_bjt': test['valid_bjt'],
        'fold': fold.fold,
        'y': test['y'],
        'cap_mw': test['cap_mw'],
        OLS_COL: pred_ols,
    })
    xgb_means, rf_means = [], []
    t_ols = time.time() - started
    t_tree = 0.0
    if compute_tree:
        t0 = time.time()
        for sd in seeds:
            xgb_m, rf_m = _models(pvc, tb, sd)
            xgb_m.fit(train[pvc.FULL_FEATS], train['y'])
            p_xgb = np.clip(
                xgb_m.predict(test[pvc.FULL_FEATS]), 0.0, cap,
            )
            rf_m.fit(train[pvc.FULL_FEATS], train['y'])
            p_rf = np.clip(
                rf_m.predict(test[pvc.FULL_FEATS]), 0.0, cap,
            )
            out[f'{XGB_COL}_s{sd}'] = p_xgb
            out[f'{RF_COL}_s{sd}'] = p_rf
            xgb_means.append(p_xgb)
            rf_means.append(p_rf)
        out[XGB_COL] = np.mean(np.column_stack(xgb_means), axis=1)
        out[RF_COL] = np.mean(np.column_stack(rf_means), axis=1)
        t_tree = time.time() - t0
    info = {
        'fold': fold.fold,
        'n_train_rows': int(len(train)),
        'n_test_rows': int(len(test)),
        'sec_ols': round(t_ols, 2),
        'sec_trees_3seeds': round(t_tree, 2),
        'sec_total': round(time.time() - started, 2),
    }
    return out, info


def _write_partial(parts: list[pd.DataFrame], infos: list[dict],
                   reason: str) -> Path:
    """Save partial diagnostics to git-ignored logs directory."""
    PARTIAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    tag = time.strftime('%Y%m%d_%H%M%S')
    diag_path = PARTIAL_LOG_DIR / f'partial_{tag}.json'
    payload = {
        'reason': reason,
        'n_folds_completed': len(parts),
        'fold_timings': infos,
    }
    diag_path.write_text(
        json.dumps(payload, indent=1) + '\n', encoding='utf-8',
    )
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(
            PARTIAL_LOG_DIR / f'partial_{tag}.parquet', index=False,
        )
    return diag_path


def main() -> None:
    """Run method controls with time-budget protection and verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--seeds', type=str,
                        default='20261222,20261223,20261224')
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument('--time-budget-sec', type=float, default=3600.0)
    parser.add_argument('--no-trees', action='store_true',
                        help='only run OLS14 (fast timing check)')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    if not seeds:
        parser.error('at least one seed is required')
    if args.limit_folds > 0 and args.out_dir == DEFAULT_OUT:
        out_dir = ROOT / 'projects/pv_pvod_day_ahead/logs/smoke_controls'
    else:
        out_dir = args.out_dir
    if (
        out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite
    ):
        parser.error(f'output directory is not empty: {out_dir}')

    started_all = time.time()
    pvc = _pvc_local()
    tb = _load_module(
        'tree_benchmark',
        ROOT / 'projects/pv_pvod_day_ahead/method_controls/tree_benchmark.py',
    )
    cfg = pvc._load_config(args.config)
    data = pvc._load_data(cfg)
    folds = pd.read_csv(
        ROOT / 'projects/pv_pvod_day_ahead/reports'
        / 'business_day_ahead/fold_summary.csv',
    )
    if args.limit_folds > 0:
        folds = folds.head(args.limit_folds).copy()
    compute_tree = not args.no_trees
    print(
        f'[B controls] folds={len(folds)} seeds={seeds} '
        f'compute_tree={compute_tree} budget={args.time_budget_sec}s '
        f'out={out_dir}',
        flush=True,
    )

    parts, infos = [], []
    items = list(folds.itertuples(index=False))
    stopped_early = False
    for fold in progress_bar.wrap_iter(
        items, total=len(items), desc='B-controls',
    ):
        part, info = _fit_fold(
            data, fold, pvc, tb, seeds, compute_tree=compute_tree,
        )
        parts.append(part)
        infos.append(info)
        used = time.time() - started_all
        eta = (
            used / len(parts) * (len(items) - len(parts))
        )
        print(
            f'[B-controls] done {len(parts)}/{len(items)} '
            f'fold={info["fold"]} sec={info["sec_total"]:.2f} '
            f'total_used={used:.1f}s est_remaining={eta:.1f}s',
            flush=True,
        )
        if used > args.time_budget_sec:
            stopped_early = True
            diag = _write_partial(
                parts, infos, 'time_budget_exceeded',
            )
            print(
                f'[B-controls] TIME BUDGET exceeded at {len(parts)} '
                f'folds; partial saved to {diag}; exiting cleanly.',
                flush=True,
            )
            break

    if stopped_early:
        raise SystemExit(3)

    new = pd.concat(parts, ignore_index=True)
    if args.limit_folds == 0:
        base = pd.read_parquet(pvc._prediction_path(
            cfg, 'business_day_ahead',
        ))
        merge_cols = [
            c for c in new.columns
            if c not in ('fold', 'y', 'cap_mw')
        ]
        merged = base.merge(
            new[merge_cols], on=['station', 'valid_bjt'],
            how='left', validate='one_to_one',
        )
        if len(merged) != 105083:
            raise AssertionError(f'coverage failed: {len(merged)}')
        res = merged
    else:
        res = new

    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out_dir / 'predictions.parquet', index=False)
    pd.DataFrame(infos).to_csv(out_dir / 'fold_summary.csv', index=False)
    new_cols = [OLS_COL]
    if compute_tree:
        new_cols = [XGB_COL, RF_COL] + new_cols
    eval_models = [
        m for m in (new_cols + list(pvc.MODELS)) if m in res.columns
    ]
    rows = []
    for m in new_cols:
        if m not in res.columns:
            continue
        row = {'model': m, **pvc._basic_metrics(res, m)}
        if m in (XGB_COL, RF_COL) and compute_tree:
            per_seed = []
            for sd in seeds:
                col = f'{m}_s{sd}'
                if col in res.columns:
                    per_seed.append(
                        float(pvc._basic_metrics(res, col)[
                            'nrmse_cap_pct'
                        ])
                    )
            if per_seed:
                row['per_seed_nrmse'] = ';'.join(
                    f'{v:.4f}' for v in per_seed
                )
                row['per_seed_std'] = float(np.std(per_seed))
        rows.append(row)
    for m in [x for x in eval_models if x not in new_cols]:
        rows.append({'model': m, **pvc._basic_metrics(res, m)})
    metrics_df = pd.DataFrame(rows).sort_values(
        'nrmse_cap_pct',
    ).reset_index(drop=True)
    metrics_df.to_csv(out_dir / 'metrics_overall.csv', index=False)

    summary = {
        'role': 'method_control',
        'protocol': 'business_day_ahead',
        'frame_rows_expected': 105083 if args.limit_folds == 0 else None,
        'limit_folds': int(args.limit_folds),
        'seeds': seeds,
        'nrmse_cap_pct': {
            str(r['model']): float(r['nrmse_cap_pct'])
            for _, r in metrics_df.iterrows() if r['model'] in new_cols
        },
        'hyperparameters': {
            'xgb': 'unchanged from tree_benchmark._xgb (n_est=500, '
                   'lr=0.05, depth=6, subsample=0.8, n_jobs=8)',
            'rf': 'unchanged model hyperparams from tree_benchmark._rf '
                  '(n_est=200, min_samples_leaf=2, n_jobs=8 parallel)',
            'ols14': 'pvc._ols_predict with pvc.FULL_FEATS and clip',
            'reported_point_for_xgb_rf': 'mean prediction across seeds '
                                         '(per-seed metrics also listed)',
        },
        'elapsed_total_sec': round(time.time() - started_all, 2),
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, indent=1) + '\n', encoding='utf-8',
    )
    print(
        '\nOVERALL\n',
        metrics_df[metrics_df['model'].isin(new_cols)].round(4).to_string(
            index=False,
        ),
        flush=True,
    )
    print(f'[B controls] wrote {out_dir}', flush=True)


def _pvc_local():
    """Load pvod_forecast module by file path."""
    return _load_module(
        'pvod_forecast',
        ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py',
    )


if __name__ == '__main__':
    main()
