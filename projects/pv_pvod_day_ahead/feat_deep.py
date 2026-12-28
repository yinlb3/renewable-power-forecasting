# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-28
# @author yinlb
"""Stratified and multi-seed paired analysis for feature ablation winners."""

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


core_metrics = _load_mod('cm_fd', CORE_DIR / 'metrics.py')
core_boot = _load_mod('cb_fd', CORE_DIR / 'bootstrap.py')


def main() -> None:
    """Compute stratified paired bootstrap and multi-seed robustness."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out-dir', type=Path,
        default=REPORTS / 'improve_feat_summary')
    parser.add_argument(
        '--input-dir', type=Path,
        default=REPORTS / 'improve_feat_ablation')
    args = parser.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f'Refusing to overwrite {args.out_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=False)

    cfg = yaml.safe_load(
        (CASE_DIR / 'config.yaml').read_text(encoding='utf-8'))
    pcfg = cfg['protocol']
    n_boot = int(pcfg['n_bootstrap'])
    boot_seed = int(pcfg['bootstrap_seed'])
    base_dir = args.input_dir
    seeds = [int(s) for s in cfg['improve_feat']['seeds']]
    main_seed = int(cfg['seed'])
    dfs = {}
    for s in seeds:
        dfs[s] = pd.read_parquet(base_dir / f'seed_{s}/predictions.parquet')

    main_res = dfs[main_seed].copy()
    models = ['lgbm_full', 'lgbm_phys', 'linear_sw_cosz',
              'f_phys', 'f_ctx', 'f_phys_ctx']
    # Add 3-seed mean prediction of f_phys_ctx and f_base for extra robustness.
    mean_frame = main_res[['station', 'valid_bjt', 'day', 'month',
                           'fold', 'y', 'cap_mw', 'cosz',
                           'nwp_globalirrad', 'lgbm_full',
                           'linear_sw_cosz']].copy()
    for col in ['f_base', 'f_phys', 'f_ctx', 'f_phys_ctx']:
        mean_frame[col] = main_res[col].to_numpy('float64')
        arr = np.mean([dfs[s][col].to_numpy('float64') for s in seeds], axis=0)
        mean_frame['mean_' + col] = arr

    ms_models = ['lgbm_full', 'f_base', 'f_phys_ctx', 'mean_f_base',
                 'mean_f_phys', 'mean_f_ctx', 'mean_f_phys_ctx']
    ms_ov = pd.DataFrame([{'model': m, **core_metrics.basic_metrics(
        mean_frame, m)} for m in ms_models])
    ms_ci, ms_con = core_boot.paired_bootstrap(
        mean_frame, n_boot, boot_seed, ms_models,
        bases=['lgbm_full', 'mean_f_base'])
    ms_ov.to_csv(args.out_dir / 'multiseed_mean_metrics.csv', index=False)
    ms_con.to_csv(args.out_dir / 'multiseed_mean_contrasts.csv', index=False)
    ms_ci.to_csv(args.out_dir / 'multiseed_mean_ci.csv', index=False)

    # Main seed stratified analyses: by station, month and cs_bin.
    by_st = []
    for stn, g in main_res.groupby('station'):
        r = {'station': stn, 'n': len(g)}
        for m in ['lgbm_full', 'f_phys', 'f_ctx', 'f_phys_ctx']:
            r[m] = float(100 * np.sqrt(np.mean(
                ((g[m] - g['y']) / g['cap_mw']) ** 2)))
        _, con_s = core_boot.paired_bootstrap(
            g, n_boot, boot_seed, ['lgbm_full', 'f_phys_ctx'],
            bases=['lgbm_full'])
        r_s = con_s.iloc[0]
        r['phys_ctx_diff_pp'] = float(r_s['diff_pp'])
        r['phys_ctx_ci_low'] = float(r_s['ci_low_pp'])
        r['phys_ctx_ci_high'] = float(r_s['ci_high_pp'])
        by_st.append(r)
    pd.DataFrame(by_st).to_csv(
        args.out_dir / 'station_paired_diffs.csv', index=False)

    by_mo = []
    for mo, g in main_res.groupby('month'):
        r = {'month': mo, 'n': len(g)}
        m_list = [
            'lgbm_full', 'linear_sw_cosz', 'f_phys', 'f_ctx', 'f_phys_ctx']
        for m in m_list:
            r[m] = float(100 * np.sqrt(np.mean(
                ((g[m] - g['y']) / g['cap_mw']) ** 2)))
        by_mo.append(r)
    pd.DataFrame(by_mo).to_csv(args.out_dir / 'month_nrmse.csv', index=False)

    # Exogenous cs_index bins (same thresholds as baseline & SOTA reports).
    cs_floor = float(np.cos(np.deg2rad(float(pcfg['daytime_zenith_deg']))))
    cs_edges = [float(x) for x in cfg['stage_diag']['cs_bin_edges']]
    main_res['cs_bin'] = pd.cut(
        main_res['nwp_globalirrad'] / (
            1361.0 * main_res['cosz'].clip(lower=cs_floor)),
        bins=[-np.inf, *cs_edges, np.inf],
        labels=['cs<0.4', '0.4-0.75', 'cs>0.75'])
    cs_out = []
    for label, g in main_res.groupby('cs_bin', observed=True):
        r = {'group': str(label), 'n': len(g)}
        m_list = [
            'lgbm_full', 'linear_sw_cosz', 'f_phys', 'f_ctx', 'f_phys_ctx']
        for m in m_list:
            r[m] = float(100 * np.sqrt(np.mean(
                ((g[m] - g['y']) / g['cap_mw']) ** 2)))
        _, con_c = core_boot.paired_bootstrap(
            g, n_boot, boot_seed, ['lgbm_full', 'f_phys_ctx'],
            bases=['lgbm_full'])
        r['phys_ctx_diff_pp'] = float(con_c.iloc[0]['diff_pp'])
        r['phys_ctx_ci_low'] = float(con_c.iloc[0]['ci_low_pp'])
        r['phys_ctx_ci_high'] = float(con_c.iloc[0]['ci_high_pp'])
        cs_out.append(r)
    pd.DataFrame(cs_out).to_csv(
        args.out_dir / 'cs_strata_paired_diffs.csv', index=False)

    # Fold win counts for f_phys_ctx vs lgbm_full and vs linear_sw_cosz.
    wins_full, wins_lin = 0, 0
    deltas_f, deltas_l = [], []
    for fld, g in main_res.groupby('fold'):
        cap = g['cap_mw']
        a = 100 * np.sqrt(np.mean(((g['f_phys_ctx'] - g['y']) / cap) ** 2))
        b = 100 * np.sqrt(np.mean(((g['lgbm_full'] - g['y']) / cap) ** 2))
        c = 100 * np.sqrt(np.mean(((g['linear_sw_cosz'] - g['y']) / cap) ** 2))
        deltas_f.append(float(a - b))
        deltas_l.append(float(a - c))
        wins_full += int(a < b)
        wins_lin += int(a < c)
    summary = {
        'main_seed_nrmse': {m: float(100 * np.sqrt(np.mean(
            ((main_res[m] - main_res['y']) / main_res['cap_mw']) ** 2)))
            for m in ['lgbm_full', 'f_phys', 'f_ctx', 'f_phys_ctx']},
        'f_phys_ctx_fold_wins_vs_lgbm_full': [
            wins_full, int(main_res['fold'].nunique())],
        'f_phys_ctx_fold_wins_vs_linear_sw_cosz': [
            wins_lin, int(main_res['fold'].nunique())],
        'mean_fold_diff_vs_lgbm_full_pp': float(np.mean(deltas_f)),
        'median_fold_diff_vs_lgbm_full_pp': float(np.median(deltas_f)),
        'multiseed_mean_nrmse': (
            ms_ov.set_index('model')['nrmse_cap_pct'].to_dict()),
    }
    (args.out_dir / 'feat_deep_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('MS contrasts:\n',
          ms_con.round(4).to_string(index=False), flush=True)
    cs_show = pd.DataFrame(cs_out).round(4).to_string(index=False)
    print('CS strata:\n', cs_show, flush=True)


if __name__ == '__main__':
    main()
