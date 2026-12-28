# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-28
# @author yinlb
"""Consolidate completed PVOD baselines and run stratified diagnostics.

Uses tracked summary/metric tables plus the locally reproduced primary
prediction parquet (verified against the tracked summary). All outputs go
to a new directory (refuses to overwrite an existing directory).
LMD irradiance is used only for ex-post NWP-quality QC and never as a model
feature or group label for skill stratification.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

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


pvc = _load_mod('pvc_bl_diag', CASE_DIR / 'pvod_forecast.py')
core_boot = _load_mod('core_boot_diag', CORE_DIR / 'bootstrap.py')


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _field_row(folder: str, layer: str, role: str,
               in_note: str, dcfg: dict) -> tuple[dict, list[dict]]:
    """Extract the non-primary model row from a domain baseline folder."""
    ov = pd.read_csv(REPORTS / folder / 'metrics_overall.csv')
    extra = ov.loc[~ov['model'].isin(pvc.MODELS)]
    if len(extra) != 1:
        raise ValueError(f'expected 1 domain row in {folder}, got {len(extra)}')
    r0 = extra.iloc[0]
    mlabel = str(r0['model'])
    ci_csv = pd.read_csv(REPORTS / folder / 'bootstrap_nrmse.csv')
    crow = ci_csv[ci_csv['model'] == mlabel]
    lo = float(crow.iloc[0]['ci_low']) if len(crow) else np.nan
    hi = float(crow.iloc[0]['ci_high']) if len(crow) else np.nan
    s = _read_json(REPORTS / folder / 'summary.json')
    row = {
        'layer': layer, 'model': mlabel, 'role': role,
        'n': int(s.get('n_rows', s.get('n', dcfg['expected_primary_rows']))),
        'n_folds': int(s.get('n_folds', dcfg['expected_primary_folds'])),
        'nrmse_cap_pct': float(r0['nrmse_cap_pct']),
        'ci95_low': lo, 'ci95_high': hi,
        'mae_mw': float(r0['mae_mw']),
        'bias_mw': float(r0['bias_mw']), 'r2': float(r0['r2']),
        'input_note': in_note, 'source_dir': folder,
    }
    contrasts = []
    bpath = REPORTS / folder / 'bootstrap_contrast.csv'
    if bpath.is_file():
        bdf = pd.read_csv(bpath)
        for _, br in bdf.iterrows():
            cname = str(br['contrast'])
            if 'lgbm_full' in cname or 'linear_sw_cosz' in cname:
                contrasts.append({
                    'source_dir': folder, 'contrast': cname,
                    'diff_pp': float(br['diff_pp']),
                    'ci_low_pp': float(br['ci_low_pp']),
                    'ci_high_pp': float(br['ci_high_pp']),
                    'prob_better': float(br['prob_better']),
                })
    return row, contrasts


def _collect_overall(dcfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the layered baseline/method table and contrast table."""
    rows = []
    prim = _read_json(REPORTS / 'business_day_ahead/summary.json')
    b_ci = pd.read_csv(REPORTS / 'business_day_ahead/bootstrap_nrmse.csv')
    ci_map = {r['model']: (r['ci_low'], r['ci_high'])
              for _, r in b_ci.iterrows()}
    role_map = {
        'lgbm_full': 'primary_14feat_lgbm',
        'lgbm_phys': 'primary_lgbm_ghi_cosz',
        'linear_sw_cosz': 'primary_linear_anchor',
        'lgbm_swdown': 'primary_lgbm_ghi_only',
        'linear_swdown': 'primary_linear_ghi_only',
        'climatology': 'primary_climatology',
        'nwp_direct': 'primary_nwp_direct',
    }
    for m in prim['models']:
        name = m['model']
        lo, hi = ci_map[name]
        rows.append({
            'layer': 'A_primary_7', 'model': name, 'role': role_map[name],
            'n': m['n'], 'n_folds': int(dcfg['expected_primary_folds']),
            'nrmse_cap_pct': m['nrmse_cap_pct'],
            'ci95_low': lo, 'ci95_high': hi,
            'mae_mw': m['mae_mw'], 'bias_mw': m['bias_mw'], 'r2': m['r2'],
            'input_note': 'NWP-only (+geometry/cs_index/temp_cell)',
            'source_dir': 'business_day_ahead',
        })

    for folder, role, in_note in [
        ('anen_business_day_ahead', 'field_baseline_adapted',
         'NWP GHI/DNI (DHI closed) + NWP T analog; cutoff-prior pool'),
        ('larson_business_day_ahead', 'field_baseline_adapted',
         'NWP GHI + theta_z OLS (naive variant)'),
        ('physical_business_day_ahead', 'physical_chain_adapted_partial',
         'NWP GHI/DNI physical chain, zero fitted labels'),
    ]:
        r, _ = _field_row(folder, 'B_field_adapt', role, in_note, dcfg)
        rows.append(r)

    mc = _read_json(REPORTS / 'method_controls_105083/summary.json')
    for mlabel, mkey in [
        ('random_forest_3seed', 'random_forest_full'),
        ('xgboost_3seed', 'xgboost_full'),
        ('ols14', 'linear_full14'),
    ]:
        rows.append({
            'layer': 'C_method_control', 'model': mlabel,
            'role': 'method_control_not_field_baseline',
            'n': int(dcfg['expected_primary_rows']),
            'n_folds': int(dcfg['expected_primary_folds']),
            'nrmse_cap_pct': float(mc['nrmse_cap_pct'][mkey]),
            'ci95_low': np.nan, 'ci95_high': np.nan,
            'mae_mw': np.nan, 'bias_mw': np.nan, 'r2': np.nan,
            'input_note': 'NWP-only 14 features (OLS14 same 14)',
            'source_dir': 'method_controls_105083',
        })

    cu = _read_json(REPORTS / 'cross_unet_business_day_ahead/summary.json')
    rows.append({
        'layer': 'D_deep_with_history', 'model': 'cross_unet_hist',
        'role': cu['role'],
        'n': int(cu['n']), 'n_folds': int(cu['n_folds']),
        'nrmse_cap_pct': float(cu['nrmse_cap_pct']),
        'ci95_low': float(cu['ci95_low']), 'ci95_high': float(cu['ci95_high']),
        'mae_mw': float(cu['mae_mw']), 'bias_mw': float(cu['bias_mw']),
        'r2': float(cu['r2']),
        'input_note': (
            'cutoff-prior 24h LMD+power + target NWP (separate table)'),
        'source_dir': 'cross_unet_business_day_ahead',
    })
    df = pd.DataFrame(rows)
    ref = float(df.loc[df['model'] == 'linear_sw_cosz',
                       'nrmse_cap_pct'].iloc[0])
    best = float(df.loc[df['model'] == 'lgbm_full',
                        'nrmse_cap_pct'].iloc[0])
    df['diff_vs_linear_sw_cosz_pp'] = df['nrmse_cap_pct'] - ref
    df['diff_vs_lgbm_full_pp'] = df['nrmse_cap_pct'] - best

    # Merge all tracked contrast tables into one reference table.
    crows = []
    for folder in [
        'business_day_ahead', 'anen_business_day_ahead',
        'larson_business_day_ahead', 'physical_business_day_ahead',
        'cross_unet_business_day_ahead',
    ]:
        p = REPORTS / folder / 'bootstrap_contrast.csv'
        if not p.is_file():
            continue
        for _, br in pd.read_csv(p).iterrows():
            crows.append({
                'source_dir': folder, 'contrast': br['contrast'],
                'diff_pp': float(br['diff_pp']),
                'ci_low_pp': float(br['ci_low_pp']),
                'ci_high_pp': float(br['ci_high_pp']),
                'prob_better': float(br['prob_better']),
            })
    return df, pd.DataFrame(crows).drop_duplicates(
        subset=['source_dir', 'contrast'])


def _write_strata(out_dir: Path, base_tag: str) -> dict:
    """Write stratified diagnostics into an already-created new out_dir."""
    cfg = pvc._load_config(CASE_DIR / 'config.yaml')
    dcfg = cfg['stage_diag']
    st = pd.read_parquet(cfg['paths']['processed'])
    st['valid_bjt'] = pd.to_datetime(st['valid_bjt'])
    bpath = pvc._prediction_path(cfg, base_tag)
    if not bpath.is_file():
        raise FileNotFoundError(
            f'{bpath} missing; run pvod_forecast.py '
            f'--tag {base_tag} --embargo-hours 16 first')
    base = pd.read_parquet(bpath)
    base['valid_bjt'] = pd.to_datetime(base['valid_bjt'])
    df = base.merge(
        st[['station', 'valid_bjt', 'nwp_directirrad', 'lmd_totalirrad']],
        on=['station', 'valid_bjt'], how='left', validate='one_to_one',
    )
    cs_floor = float(np.cos(np.deg2rad(
        float(cfg['protocol']['daytime_zenith_deg']))))
    cs_edges = [float(x) for x in dcfg['cs_bin_edges']]
    df['cs_index_eval'] = df['nwp_globalirrad'] / (
        1361.0 * df['cosz'].clip(lower=cs_floor))

    def _q(group: pd.DataFrame) -> dict:
        nwp = group['nwp_globalirrad'].to_numpy('float64')
        lmd = group['lmd_totalirrad'].to_numpy('float64')
        y = group['y'].to_numpy('float64')
        ok = np.isfinite(nwp) & np.isfinite(lmd)
        row = {
            'n': int(len(group)),
            'nwp_vs_lmd_ghi_corr': float(np.corrcoef(nwp[ok], lmd[ok])[0, 1]),
            'lmd_ghi_vs_power_corr': float(np.corrcoef(lmd[ok], y[ok])[0, 1]),
            'nwp_ghi_bias_wm2': float(np.mean(nwp[ok] - lmd[ok])),
            'nwp_ghi_rmse_wm2': float(
                np.sqrt(np.mean((nwp[ok] - lmd[ok]) ** 2))),
        }
        for m in ['lgbm_full', 'lgbm_phys', 'linear_sw_cosz', 'nwp_direct']:
            row[m + '_nrmse'] = float(100.0 * np.sqrt(np.mean(
                ((group[m] - group['y']) / group['cap_mw']) ** 2)))
        return row

    overall_q = _q(df)
    st_q = pd.DataFrame([{'station': k, **_q(g)}
                         for k, g in df.groupby('station')]).sort_values(
        'station')

    nwp_full = st[['station', 'valid_bjt', 'nwp_globalirrad', 'day']].copy()
    nwp_full['nwp_abs_diff'] = nwp_full.groupby(
        'station')['nwp_globalirrad'].diff().abs()
    nwp_full['dt_min'] = (
        nwp_full.groupby('station')['valid_bjt'].diff()
        .dt.total_seconds() / 60.0
    )
    nwp_full.loc[nwp_full['dt_min'] != 15.0, 'nwp_abs_diff'] = np.nan
    day_ramp = nwp_full.groupby(['station', 'day'])['nwp_abs_diff'].mean()
    day_ramp.name = 'nwp_intraday_absdiff'
    df = df.merge(day_ramp.reset_index(), on=['station', 'day'], how='left')

    df['cs_bin'] = pd.cut(
        df['cs_index_eval'], bins=[-np.inf, *cs_edges, np.inf],
        labels=['cs_index<0.4_overcast_like', 'cs_index_0.4-0.75_mixed',
                'cs_index>0.75_clear_like'])
    r_lo, r_hi = df['nwp_intraday_absdiff'].quantile([1 / 3, 2 / 3]).tolist()
    df['ramp_bin'] = pd.cut(
        df['nwp_intraday_absdiff'],
        bins=[-np.inf, r_lo, r_hi, np.inf],
        labels=['low_nwp_variability', 'mid_nwp_variability',
                'high_nwp_variability'])

    models = ['lgbm_full', 'lgbm_phys', 'linear_sw_cosz']
    group_rows = []
    for dim in ['cs_bin', 'ramp_bin']:
        for label, g in df.groupby(dim, observed=True):
            sub = g.dropna(subset=['nwp_intraday_absdiff']).copy()
            _, contrast = core_boot.paired_bootstrap(
                sub, int(cfg['protocol']['n_bootstrap']),
                int(cfg['protocol']['bootstrap_seed']), models,
                bases=['linear_sw_cosz'],
            )
            cr_map = {r['contrast']: r for _, r in contrast.iterrows()}
            c_row = cr_map['lgbm_full minus linear_sw_cosz']
            q = _q(sub)
            group_rows.append({
                'strat_dim': dim, 'group': str(label), 'n': len(sub),
                'frac': float(len(sub) / len(df)),
                'lgbm_full_nrmse': float(100 * np.sqrt(np.mean(
                    ((sub['lgbm_full'] - sub['y']) / sub['cap_mw']) ** 2))),
                'lgbm_phys_nrmse': float(100 * np.sqrt(np.mean(
                    ((sub['lgbm_phys'] - sub['y']) / sub['cap_mw']) ** 2))),
                'linear_sw_cosz_nrmse': float(100 * np.sqrt(np.mean(
                    ((sub['linear_sw_cosz'] - sub['y'])
                     / sub['cap_mw']) ** 2))),
                'full_minus_lincosz_diff_pp': float(c_row['diff_pp']),
                'full_minus_lincosz_ci_low': float(c_row['ci_low_pp']),
                'full_minus_lincosz_ci_high': float(c_row['ci_high_pp']),
                'full_minus_lincosz_prob_better': float(c_row['prob_better']),
                'nwp_vs_lmd_ghi_corr': q['nwp_vs_lmd_ghi_corr'],
                'lmd_ghi_vs_power_corr': q['lmd_ghi_vs_power_corr'],
            })
            print(f'Stratum {dim}={label} done n={len(sub)} '
                  f'diff={c_row["diff_pp"]:.3f}', flush=True)

    by_fold = pd.read_csv(REPORTS / 'business_day_ahead/metrics_by_fold.csv')
    piv = by_fold.pivot(index='fold', columns='model', values='nrmse_cap_pct')
    fold_rows = pd.DataFrame({
        'fold': piv.index,
        'lgbm_full': piv['lgbm_full'].to_numpy(),
        'linear_sw_cosz': piv['linear_sw_cosz'].to_numpy(),
    })
    fold_rows['station'] = fold_rows['fold'].str.split('_').str[0]
    fold_rows['month'] = fold_rows['fold'].str.split('_').str[1]
    fold_rows['full_minus_lincosz'] = (
        fold_rows['lgbm_full'] - fold_rows['linear_sw_cosz'])
    f_by_st = fold_rows.groupby('station').agg(
        n_folds=('fold', 'count'),
        n_wins_full=('full_minus_lincosz', lambda s: int((s < 0).sum())),
        mean_diff_pp=('full_minus_lincosz', 'mean'),
        median_diff_pp=('full_minus_lincosz', 'median'),
    ).reset_index()
    f_by_mo = fold_rows.groupby('month').agg(
        n_stations=('fold', 'count'),
        n_wins_full=('full_minus_lincosz', lambda s: int((s < 0).sum())),
        mean_diff_pp=('full_minus_lincosz', 'mean'),
        lgbm_full_mean_nrmse=('lgbm_full', 'mean'),
        lincosz_mean_nrmse=('linear_sw_cosz', 'mean'),
    ).reset_index()
    worst10 = fold_rows.sort_values(
        'full_minus_lincosz', ascending=False).head(10)

    for name, tdf in [
        ('nwp_quality_by_station.csv', st_q),
        ('nwp_stratified_skill_bootstrap.csv', pd.DataFrame(group_rows)),
        ('fold_wins_by_station.csv', f_by_st),
        ('fold_wins_by_month.csv', f_by_mo),
        ('worst10_folds_vs_linear.csv', worst10),
    ]:
        p = out_dir / name
        if p.exists():
            raise FileExistsError(f'not overwriting {p}')
        tdf.to_csv(p, index=False)

    return {
        'overall_nwp_quality': overall_q,
        'cs_bin_edges': [float(x) for x in dcfg['cs_bin_edges']],
        'nwp_absdiff_tercile_thresholds_wm2': [float(r_lo), float(r_hi)],
    }


def main() -> None:
    """Run baseline consolidation into a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out-dir', type=Path,
        default=REPORTS / 'baseline_synthesis',
        help='New output directory (must not already exist)',
    )
    parser.add_argument('--base-tag', default='business_day_ahead')
    args = parser.parse_args()
    out_dir = args.out_dir
    if out_dir.exists():
        raise SystemExit(f'Refusing to overwrite existing dir: {out_dir}')

    print('Collecting layered baseline table...', flush=True)
    cfg = pvc._load_config(CASE_DIR / 'config.yaml')
    overall, contrasts = _collect_overall(cfg['stage_diag'])
    out_dir.mkdir(parents=True, exist_ok=False)
    overall.to_csv(out_dir / 'layered_baseline_summary.csv', index=False)
    contrasts.to_csv(out_dir / 'tracked_bootstrap_contrasts.csv', index=False)
    cols_show = ['layer', 'model', 'nrmse_cap_pct',
                 'diff_vs_linear_sw_cosz_pp']
    print(overall[cols_show].round(3).to_string(index=False), flush=True)

    print('Running NWP quality and NWP-stratified bootstrap...', flush=True)
    info = _write_strata(out_dir, args.base_tag)
    prim = _read_json(REPORTS / 'business_day_ahead/summary.json')
    ref_map = {m['model']: m['nrmse_cap_pct'] for m in prim['models']}
    base_ov = pd.read_csv(out_dir / 'layered_baseline_summary.csv')
    prim_rows = base_ov[base_ov['layer'] == 'A_primary_7']
    max_diff = max(
        abs(float(r['nrmse_cap_pct']) - ref_map[str(r['model'])])
        for _, r in prim_rows.iterrows()
    )
    summary = {
        'scope': 'PVOD v5 only, business_day_ahead 87 folds / 105,083 rows',
        'nwp_lmd_usage': (
            'LMD irradiance used only for ex-post NWP QC correlation, '
            'never input or group label'
        ),
        'reproduction_check': {
            'base_tag': args.base_tag,
            'max_nrmse_diff_vs_tracked': float(max_diff),
        },
        **info,
    }
    (out_dir / 'diagnostic_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print('Baseline synthesis written to', out_dir, flush=True)


if __name__ == '__main__':
    main()
