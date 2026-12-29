# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-30
# @author yinlb
"""Cross-variant paired comparison for MATNet daytime-mask intervention."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = Path(__file__).resolve().parent
CORE_DIR = ROOT / 'core'
REPORTS = ROOT / 'projects/pv_pvod_day_ahead/reports'


def _load_mod(name: str, path: Path):
    """Load module by path without modifying sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


core_metrics = _load_mod('cm_dayloss', CORE_DIR / 'metrics.py')
core_boot = _load_mod('cb_dayloss', CORE_DIR / 'bootstrap.py')


def main() -> None:
    """Compare orig, train_only and train_and_val variants on primary frame."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--matnet-dir', type=Path,
        default=REPORTS / 'matnet_nwp_business_day_ahead')
    parser.add_argument(
        '--out-dir', type=Path, default=REPORTS / 'dayloss_synthesis')
    args = parser.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f'Refusing to overwrite {args.out_dir}')

    cfg = yaml.safe_load(
        (CASE_DIR / 'config.yaml').read_text(encoding='utf-8'))
    pcfg = cfg['protocol']
    dcfg = cfg['stage_diag']
    n_boot = int(pcfg['n_bootstrap'])
    boot_seed = int(pcfg['bootstrap_seed'])
    n_expected = int(dcfg['expected_primary_rows'])
    std_max = float(dcfg['collapse_std_max'])
    dirs = {
        'matnet_orig': args.matnet_dir,
        'matnet_dayloss_only': REPORTS / 'matnet_train_only_business_day_ahead',
        'matnet_dayval': REPORTS / 'matnet_train_and_val_business_day_ahead',
    }
    base = pd.read_parquet(args.matnet_dir / 'predictions.parquet')
    cols_keep = [
        'station', 'valid_bjt', 'day', 'month', 'fold', 'y', 'cap_mw',
        'cosz', 'nwp_globalirrad', 'lgbm_full', 'linear_sw_cosz',
    ]
    merged = base[cols_keep].copy()
    fold_summaries = {}
    for label, d in dirs.items():
        p = d / 'predictions.parquet'
        if not p.is_file():
            raise SystemExit(f'Missing finished predictions: {p}')
        df = pd.read_parquet(p)
        col = 'matnet_fw' if 'matnet_fw' in df.columns else label
        msum = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
        err = (df[col] - df['y']) / df['cap_mw']
        recomp = float(100.0 * np.sqrt(np.mean(err.to_numpy('float64') ** 2)))
        if abs(recomp - float(msum['nrmse_cap_pct'])) > 1e-6:
            raise SystemExit(
                f'Parquet/summary mismatch in {d}: {recomp:.6f} vs '
                f"{msum['nrmse_cap_pct']}")
        df = df.rename(columns={col: label})
        merged = merged.merge(
            df[['station', 'valid_bjt', label]],
            on=['station', 'valid_bjt'], how='left', validate='one_to_one')
        fs = pd.read_csv(d / 'fold_summary.csv')
        fold_summaries[label] = fs
    variant_cols = ['matnet_orig', 'matnet_dayloss_only', 'matnet_dayval']
    if len(merged) != n_expected or merged[variant_cols].isna().any().any():
        raise AssertionError('cross-variant merge incomplete')

    models = ['lgbm_full', 'linear_sw_cosz', 'matnet_orig',
              'matnet_dayloss_only', 'matnet_dayval']
    ov = pd.DataFrame([{'model': m, **core_metrics.basic_metrics(merged, m)}
                       for m in models])
    ci, contrast = core_boot.paired_bootstrap(
        merged, n_boot, boot_seed, models,
        bases=['matnet_orig', 'lgbm_full'])

    # Collapse and station09 diagnostics per variant.
    variant_rows = []
    for m in models:
        pcap = merged[m] / merged['cap_mw']
        fstd = pcap.groupby(merged['fold']).std()
        s09 = merged.loc[merged['station'] == 'station09']
        fs = fold_summaries.get(m)
        variant_rows.append({
            'model': m,
            'nrmse': float(100 * np.sqrt(np.mean(
                ((merged[m] - merged['y']) / merged['cap_mw']) ** 2))),
            'bias_mw': float(np.mean(merged[m] - merged['y'])),
            'n_folds_pred_std_lt_0_01': int((fstd < std_max).sum()),
            'pred_zero_frac_pct': float((merged[m] <= 1e-4).mean() * 100.0),
            'st09_pred_cap_mean': float((s09[m] / s09['cap_mw']).mean()),
            'st09_nrmse': float(100 * np.sqrt(np.mean(
                ((s09[m] - s09['y']) / s09['cap_mw']) ** 2))),
            'mean_best_epoch': (
                float(fs['best_epoch'].mean()) if fs is not None else np.nan),
            'median_best_epoch': (
                float(fs['best_epoch'].median()) if fs is not None else np.nan),
        })
    variant_df = pd.DataFrame(variant_rows)

    # Station summary for three MATNet variants + lgbm_full.
    st_rows = []
    for stn, g in merged.groupby('station'):
        r = {'station': stn, 'n': len(g)}
        for m in ['lgbm_full', 'linear_sw_cosz', 'matnet_orig',
                  'matnet_dayloss_only', 'matnet_dayval']:
            r[m] = float(100 * np.sqrt(np.mean(
                ((g[m] - g['y']) / g['cap_mw']) ** 2)))
        st_rows.append(r)
    st_df = pd.DataFrame(st_rows)

    # Same-subset check excluding originally collapsed folds for all variants.
    fstd_orig = (merged['matnet_orig'] / merged['cap_mw']).groupby(
        merged['fold']).std()
    keep_folds = set(fstd_orig[fstd_orig >= std_max].index)
    sub = merged.loc[merged['fold'].isin(keep_folds)].copy()
    sub_ov = pd.DataFrame([{'model': m, **core_metrics.basic_metrics(sub, m)}
                          for m in models])

    args.out_dir.mkdir(parents=True, exist_ok=False)
    merged.to_parquet(args.out_dir / 'merged_predictions.parquet', index=False)
    ov.to_csv(args.out_dir / 'metrics_overall.csv', index=False)
    ci.to_csv(args.out_dir / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(args.out_dir / 'bootstrap_contrast.csv', index=False)
    variant_df.to_csv(
        args.out_dir / 'collapse_and_st09_comparison.csv', index=False)
    st_df.to_csv(args.out_dir / 'station_comparison.csv', index=False)
    sub_ov.to_csv(
        args.out_dir / 'metrics_overall_same_noncollapsed_subset.csv',
        index=False)
    summary = {
        'n_rows': int(len(merged)),
        'n_noncollapsed_folds_used_for_subset_check': int(len(keep_folds)),
        'same_subset_nrmse': (
            sub_ov.set_index('model')['nrmse_cap_pct'].to_dict()),
        'collapse_diagnostics': variant_rows,
    }
    (args.out_dir / 'dayloss_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    print(ov.round(4).to_string(index=False), flush=True)
    print(contrast.round(4).to_string(index=False), flush=True)
    print(variant_df.round(4).to_string(index=False), flush=True)
    print(st_df.round(3).to_string(index=False), flush=True)
    print('Wrote cross-variant comparison to', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
