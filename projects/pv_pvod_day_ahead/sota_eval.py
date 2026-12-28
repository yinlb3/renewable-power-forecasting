# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-28
# @author yinlb
"""SOTA-stage evaluation of MATNet fw-only on the primary daytime frame.

Reads predictions and fold summaries written by matnet_baseline.py in a
new report directory and produces layered metrics, paired bootstrap
contrasts, stratified diagnostics and optimization/collapse checks into a
new synthesis directory (never overwrites existing files/directories).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = Path(__file__).resolve().parent
CORE_DIR = ROOT / 'core'
REPORTS = ROOT / 'projects/pv_pvod_day_ahead/reports'


def _load_mod(name: str, path: Path):
    """Load a module from path without modifying sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mb = _load_mod('mb_sota_eval', CASE_DIR / 'matnet_baseline.py')
core_metrics = _load_mod('cm_sota', CORE_DIR / 'metrics.py')
core_boot = _load_mod('cb_sota', CORE_DIR / 'bootstrap.py')


def main() -> None:
    """Run SOTA synthesis into a brand-new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--matnet-dir', type=Path,
        default=REPORTS / 'matnet_nwp_business_day_ahead',
    )
    parser.add_argument(
        '--out-dir', type=Path,
        default=REPORTS / 'sota_synthesis',
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    if out_dir.exists():
        raise SystemExit(f'Refusing to overwrite existing dir: {out_dir}')
    if not (args.matnet_dir / 'predictions.parquet').is_file():
        raise SystemExit('Missing matnet predictions.parquet in input dir')

    print('Loading MATNet full predictions and fold summary...', flush=True)
    res = pd.read_parquet(args.matnet_dir / 'predictions.parquet')
    fsum = pd.read_csv(args.matnet_dir / 'fold_summary.csv')
    msum = json.loads(
        (args.matnet_dir / 'summary.json').read_text(encoding='utf-8')
    )
    n = len(res)
    cfg = yaml.safe_load(
        (CASE_DIR / 'config.yaml').read_text(encoding='utf-8'))
    dcfg = cfg['stage_diag']
    n_expected = int(dcfg['expected_primary_rows'])
    if n != n_expected:
        raise AssertionError(f'expected {n_expected} rows, got {n}')
    mat_err = (res['matnet_fw'] - res['y']) / res['cap_mw']
    mat_recomp = float(
        100.0 * np.sqrt(np.mean(mat_err.to_numpy('float64') ** 2)))
    if abs(mat_recomp - float(msum['nrmse_cap_pct'])) > 1e-6:
        raise SystemExit(
            f'parquet nRMSE {mat_recomp:.6f} != summary.json '
            f"{msum['nrmse_cap_pct']} in {args.matnet_dir}"
        )

    # Compute model parameter counts (instance total vs active fw branch).
    model = mb._make_model(cfg['matnet'])
    total_params = int(sum(p.numel() for p in model.parameters()))
    active_params = int(
        sum(p.numel() for p in model.target_weather_input.parameters())
        + sum(p.numel() for p in model.linear3.parameters())
        + sum(p.numel() for p in model.fc2.parameters())
    )
    del model

    models = ['matnet_fw', 'lgbm_full', 'lgbm_phys',
              'linear_sw_cosz', 'lgbm_swdown', 'linear_swdown',
              'nwp_direct', 'climatology']
    overall = pd.DataFrame([
        {'model': m, **core_metrics.basic_metrics(res, m)}
        for m in models
    ])
    ci, contrast = core_boot.paired_bootstrap(
        res, int(cfg['protocol']['n_bootstrap']),
        int(cfg['protocol']['bootstrap_seed']), models,
        bases=['lgbm_full', 'linear_sw_cosz'],
    )
    ci = ci.merge(overall[['model', 'nrmse_cap_pct']], on='model', how='left')

    # Add tracked domain adaptation results relative to same references.
    extra_rows = []
    for folder, label in [
        ('anen_business_day_ahead', 'anen (tracked)'),
        ('larson_business_day_ahead', 'larson_ls (tracked)'),
        ('physical_business_day_ahead', 'physical (tracked)'),
    ]:
        b = pd.read_csv(REPORTS / folder / 'bootstrap_contrast.csv')
        ov = pd.read_csv(REPORTS / folder / 'metrics_overall.csv')
        mname = folder.split('_')[0]
        if folder.startswith('larson'):
            mname = 'larson_ls'
        elif folder.startswith('physical'):
            mname = 'physical'
        r_ov = ov[ov['model'] == mname].iloc[0]
        r_full = b[b['contrast'] == f'{mname} minus lgbm_full']
        r_lin = b[b['contrast'] == f'{mname} minus linear_sw_cosz']
        extra_rows.append({
            'model': mname, 'nrmse_cap_pct': float(r_ov['nrmse_cap_pct']),
            'vs_full_diff_pp': float(r_full.iloc[0]['diff_pp'])
            if len(r_full) else np.nan,
            'vs_full_ci_low': float(r_full.iloc[0]['ci_low_pp'])
            if len(r_full) else np.nan,
            'vs_full_ci_high': float(r_full.iloc[0]['ci_high_pp'])
            if len(r_full) else np.nan,
            'vs_lin_diff_pp': float(r_lin.iloc[0]['diff_pp'])
            if len(r_lin) else np.nan,
            'vs_lin_ci_low': float(r_lin.iloc[0]['ci_low_pp'])
            if len(r_lin) else np.nan,
            'vs_lin_ci_high': float(r_lin.iloc[0]['ci_high_pp'])
            if len(r_lin) else np.nan,
        })
    cu_sum = json.loads(
        (REPORTS / 'cross_unet_business_day_ahead/summary.json')
        .read_text(encoding='utf-8')
    )

    # By-station and by-month metrics with paired diff vs lgbm_full & lin.
    by_st = core_metrics.grouped_metrics(
        res, ['station'], ['matnet_fw', 'lgbm_full', 'linear_sw_cosz'])
    by_mo = core_metrics.grouped_metrics(
        res, ['month'], ['matnet_fw', 'lgbm_full', 'linear_sw_cosz'])

    # Exogenous NWP cs_index strata (same thresholds as baseline diagnosis).
    cs_floor = float(np.cos(np.deg2rad(
        float(cfg['protocol']['daytime_zenith_deg']))))
    cs_edges = [float(x) for x in dcfg['cs_bin_edges']]
    df = res.copy()
    df['cs_index_eval'] = df['nwp_globalirrad'] / (
        1361.0 * df['cosz'].clip(lower=cs_floor))
    df['cs_bin'] = pd.cut(
        df['cs_index_eval'], bins=[-np.inf, *cs_edges, np.inf],
        labels=['cs_index<0.4', 'cs_index_0.4-0.75', 'cs_index>0.75'])
    st_rows = []
    for label, g in df.groupby('cs_bin', observed=True):
        sub_ci, sub_con = core_boot.paired_bootstrap(
            g, int(cfg['protocol']['n_bootstrap']),
            int(cfg['protocol']['bootstrap_seed']),
            ['matnet_fw', 'lgbm_full', 'linear_sw_cosz'],
            bases=['lgbm_full', 'linear_sw_cosz'],
        )
        cr = {r['contrast']: r for _, r in sub_con.iterrows()}
        nrm = {
            m: float(100.0 * np.sqrt(np.mean(
                ((g[m] - g['y']) / g['cap_mw']) ** 2)))
            for m in ['matnet_fw', 'lgbm_full', 'linear_sw_cosz']
        }
        st_rows.append({
            'group': str(label), 'n': int(len(g)),
            **{k + '_nrmse': v for k, v in nrm.items()},
            'matnet_minus_full_pp': float(
                cr['matnet_fw minus lgbm_full']['diff_pp']),
            'matnet_minus_full_ci_low': float(
                cr['matnet_fw minus lgbm_full']['ci_low_pp']),
            'matnet_minus_full_ci_high': float(
                cr['matnet_fw minus lgbm_full']['ci_high_pp']),
            'matnet_minus_lin_pp': float(
                cr['matnet_fw minus linear_sw_cosz']['diff_pp']),
            'matnet_minus_lin_ci_low': float(
                cr['matnet_fw minus linear_sw_cosz']['ci_low_pp']),
            'matnet_minus_lin_ci_high': float(
                cr['matnet_fw minus linear_sw_cosz']['ci_high_pp']),
        })
        print(f'Stratum {label} done', flush=True)

    # Training dynamics diagnostics from fold_summary.
    be = fsum['best_epoch']
    corr_nfit_best = float(fsum['n_fit_windows'].corr(be))
    # Low-prediction variance collapse check per fold from predictions.
    cap_pred = res['matnet_fw'] / res['cap_mw']
    cap_fold_std = (res.assign(_p=cap_pred).groupby('fold')['_p']
                    .std().rename('pred_cap_std')).reset_index()
    fdiag = fsum.merge(cap_fold_std, on='fold', how='left')

    out_dir.mkdir(parents=True, exist_ok=False)
    overall.to_csv(out_dir / 'overall_with_matnet.csv', index=False)
    ci.to_csv(out_dir / 'bootstrap_ci_with_matnet.csv', index=False)
    contrast.to_csv(out_dir / 'bootstrap_contrast_with_matnet.csv', index=False)
    pd.DataFrame(extra_rows).to_csv(
        out_dir / 'domain_refs_vs_anchors.csv', index=False)
    by_st.to_csv(out_dir / 'matnet_by_station.csv', index=False)
    by_mo.to_csv(out_dir / 'matnet_by_month.csv', index=False)
    pd.DataFrame(st_rows).to_csv(
        out_dir / 'matnet_cs_strata_bootstrap.csv', index=False)
    fdiag.to_csv(out_dir / 'matnet_fold_diagnostics.csv', index=False)

    full_nrmse = float(overall.loc[overall['model'] == 'lgbm_full',
                                   'nrmse_cap_pct'].iloc[0])
    mat_nrmse = float(overall.loc[overall['model'] == 'matnet_fw',
                                  'nrmse_cap_pct'].iloc[0])
    # Count folds where fold-level nRMSE of matnet beats lgbm_full.
    f_nrm = {}
    for fld, g in res.groupby('fold'):
        m_err = 100 * np.sqrt(np.mean(((g['matnet_fw'] - g['y'])
                                      / g['cap_mw']) ** 2))
        l_err = 100 * np.sqrt(np.mean(((g['lgbm_full'] - g['y'])
                                      / g['cap_mw']) ** 2))
        f_nrm[fld] = m_err < l_err

    summary = {
        'matnet_nrmse_cap_pct': mat_nrmse,
        'matnet_ci95': [
            float(msum['ci95_low']), float(msum['ci95_high'])],
        'lgbm_full_nrmse_cap_pct': full_nrmse,
        'total_instance_params': total_params,
        'active_fw_branch_params': active_params,
        'timing_sec': msum.get('timing_sec'),
        'best_epoch_distribution': {
            'min': int(be.min()), 'median': float(be.median()),
            'mean': float(be.mean()), 'max': int(be.max()),
            'n_best_ep_eq_1': int((be == 1).sum()),
            'n_best_ep_le_5': int((be <= 5).sum()),
            'n_best_ep_lt_20': int((be < 20).sum()),
            'n_folds_total': int(len(fsum)),
        },
        'fold_nfit_windows': {
            'min': int(fsum['n_fit_windows'].min()),
            'median': float(fsum['n_fit_windows'].median()),
            'max': int(fsum['n_fit_windows'].max()),
            'corr_with_best_epoch': corr_nfit_best,
        },
        'test_nwp_filled_cells': {
            'total': int(fsum['test_nwp_filled_cells'].sum()),
            'n_folds_with_fill': int((fsum['test_nwp_filled_cells'] > 0).sum()),
        },
        'pred_cap_std_min': float(fdiag['pred_cap_std'].min()),
        'n_folds_near_constant_pred_std_lt_0_01': int(
            (fdiag['pred_cap_std'] < float(dcfg['collapse_std_max'])).sum()),
        'pred_at_zero_frac': float((res['matnet_fw'] <= 1e-6).mean()),
        'pred_at_cap_frac': float(
            (res['matnet_fw'] >= res['cap_mw'] - 1e-6).mean()),
        'n_folds_matnet_beats_lgbm_full_in_fold_nrmse': int(
            sum(f_nrm.values())),
        'cross_unet_history_reference': {
            'nrmse_cap_pct': float(cu_sum['nrmse_cap_pct']),
            'ci95': [float(cu_sum['ci95_low']), float(cu_sum['ci95_high'])],
            'note': 'includes history LMD+power; separate table only',
        },
    }
    (out_dir / 'sota_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('Wrote SOTA synthesis to', out_dir, flush=True)


if __name__ == '__main__':
    main()
