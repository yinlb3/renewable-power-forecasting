# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-26
# @author yinlb
"""Same-subset sensitivity checks for collapsed MATNet folds."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CORE_DIR = ROOT / 'core'
REPORTS = ROOT / 'work/pv_public/reports'


def _load_mod(name: str, path: Path):
    """Load module by path without changing sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


core_metrics = _load_mod('cm_sub', CORE_DIR / 'metrics.py')
core_boot = _load_mod('cb_sub', CORE_DIR / 'bootstrap.py')


def _eval_subset(df: pd.DataFrame, label: str, models: list[str]) -> dict:
    """Compute overall and paired bootstrap on one fixed subset."""
    ci, con = core_boot.paired_bootstrap(
        df, 2000, 20261222, models,
        bases=['lgbm_full', 'linear_sw_cosz'],
    )
    nrm = {
        m: float(100.0 * np.sqrt(np.mean(
            ((df[m] - df['y']) / df['cap_mw']) ** 2)))
        for m in models
    }
    out_con = {}
    for _, r in con.iterrows():
        if r['contrast'] in (
            'matnet_fw minus lgbm_full',
            'matnet_fw minus linear_sw_cosz',
            'lgbm_full minus linear_sw_cosz',
        ):
            out_con[r['contrast']] = {
                'diff_pp': float(r['diff_pp']),
                'ci_low': float(r['ci_low_pp']),
                'ci_high': float(r['ci_high_pp']),
                'prob_better': float(r['prob_better']),
            }
    print(f'Subset {label}: n={len(df)} '
          f'folds={df["fold"].nunique()}', flush=True)
    for m in models:
        print(f'  {m}: {nrm[m]:.4f}%', flush=True)
    for k, v in out_con.items():
        print(f'  {k}: {v["diff_pp"]:.4f} '
              f'[{v["ci_low"]:.4f}, {v["ci_high"]:.4f}]', flush=True)
    return {
        'label': label, 'n_rows': int(len(df)),
        'n_folds': int(df['fold'].nunique()), 'nrmse': nrm,
        'contrasts': out_con,
    }


def main() -> None:
    """Run subset sensitivity checks into a new subdirectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out-dir', type=Path,
        default=REPORTS / 'sota_synthesis/subset_checks',
    )
    args = parser.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f'Refusing to overwrite {args.out_dir}')
    res = pd.read_parquet(
        REPORTS / 'matnet_nwp_business_day_ahead/predictions.parquet')
    fsum = pd.read_csv(
        REPORTS / 'matnet_nwp_business_day_ahead/fold_summary.csv')
    res['pred_cap'] = res['matnet_fw'] / res['cap_mw']
    std_by_fold = res.groupby('fold')['pred_cap'].std()
    collapsed_std = set(std_by_fold[std_by_fold < 0.01].index.tolist())
    low_best = set(fsum.loc[fsum['best_epoch'] <= 2, 'fold'].tolist())
    all_models = ['matnet_fw', 'lgbm_full', 'lgbm_phys', 'linear_sw_cosz']

    checks = [
        _eval_subset(res, 'full_87_folds_105083', all_models),
        _eval_subset(
            res.loc[~res['fold'].isin(collapsed_std)].copy(),
            'exclude_pred_cap_std_lt_0_01', all_models),
        _eval_subset(
            res.loc[~res['fold'].isin(low_best)].copy(),
            'exclude_best_epoch_le_2', all_models),
        _eval_subset(
            res.loc[res['station'] != 'station09'].copy(),
            'exclude_station09_all_8_folds', all_models),
    ]
    out_info = {
        'collapsed_std_rule': 'fold-level pred_cap std < 0.01',
        'collapsed_std_folds': sorted(collapsed_std),
        'best_epoch_le_2_folds': sorted(low_best),
        'subset_results': checks,
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / 'subset_sensitivity.json').write_text(
        json.dumps(out_info, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    print('Wrote subset checks to', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
