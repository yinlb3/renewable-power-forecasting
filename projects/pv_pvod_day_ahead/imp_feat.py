# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-28
# @author yinlb
"""Feature-level factor ablation (2x2: physical decomposition/transposition
and exogenous NWP intra-day context) on the frozen primary frame.

Inspired by Tao et al. (2024, PTFNet) Original vs Augmented (+6 physical
features) and Ouyang et al. (2025, MSTFCN) Original vs Augmented inputs.
LGBM hyperparameters, internal early-stopping rule and training cutoffs are
identical to pvc._fit_lgb (primary lgbm_full). Inputs use ONLY target-day
NWP forecasts (known at D-1 08:00 business time), solar geometry and
metadata tilt/capacity -- no LMD or historical power. Test rows stay fixed
to the primary 105,083 daytime rows. Writes only new directories.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = Path(__file__).resolve().parent
CORE_DIR = ROOT / 'core'
METHODS_DIR = CASE_DIR / 'baselines'
REPORTS = ROOT / 'projects/pv_pvod_day_ahead/reports'


def _load_mod(name: str, path: Path):
    """Load module from path without modifying sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pvc = _load_mod('pvc_imp_feat', CASE_DIR / 'pvod_forecast.py')
pchain = _load_mod('pchain_imp_feat', METHODS_DIR / 'physical_chain.py')
core_metrics = _load_mod('cm_imp_feat', CORE_DIR / 'metrics.py')
core_boot = _load_mod('cb_imp_feat', CORE_DIR / 'bootstrap.py')


def _build_augmented(cfg: dict) -> pd.DataFrame:
    """Build physical and NWP-context features on unfiltered PVOD table."""
    st = pd.read_parquet(cfg['paths']['processed'])
    st['valid_bjt'] = pd.to_datetime(st['valid_bjt'])
    st['day'] = pd.to_datetime(st['day'])
    st['month'] = st['month'].astype(str)
    pc = cfg['physical_chain']
    tilts = pchain._tilt_lookup(cfg['paths']['metadata'])

    # Same solar geometry / tilt POA closure as physical_chain.py (NWP only).
    z, az, _ = pchain._solar_geometry(st)
    cosz = np.cos(z)
    sinz = np.sin(z)
    tilt = st['station'].map(tilts).to_numpy('float64')
    beta = np.deg2rad(tilt)
    surf_az = np.deg2rad(float(pc['surface_azimuth_deg']))
    cos_aoi = np.cos(beta) * cosz + np.sin(beta) * sinz * np.cos(az - surf_az)
    cos_aoi = np.clip(cos_aoi, -1.0, 1.0)
    ghi = st['nwp_globalirrad'].to_numpy('float64')
    dni = st['nwp_directirrad'].to_numpy('float64')
    dhi = np.maximum(ghi - dni * cosz, 0.0)
    poa_beam = dni * np.maximum(cos_aoi, 0.0)
    poa_sky = dhi * (1.0 + np.cos(beta)) / 2.0
    poa_gnd = ghi * float(pc['albedo']) * (1.0 - np.cos(beta)) / 2.0
    poa = poa_beam + poa_sky + poa_gnd
    st['cos_aoi'] = cos_aoi
    st['nwp_dhi'] = dhi
    st['nwp_diffuse_frac'] = dhi / np.maximum(ghi, 10.0)
    st['nwp_beam_ratio'] = dni / np.maximum(ghi, 10.0)
    st['nwp_poa'] = poa
    st['poa_cell_temp'] = (
        st['nwp_temperature'].to_numpy('float64')
        + (float(pc['noct_c']) - 20.0) / 800.0 * poa
    )

    # Exogenous NWP intra-day context on regular 15-min grids (shift by slots).
    fcfg = cfg['improve_feat']
    w_s = int(fcfg['ctx_roll_short'])
    w_l = int(fcfg['ctx_roll_long'])
    ctx_parts = []
    for stn, g in st.groupby('station', sort=True):
        g = g.drop_duplicates('valid_bjt', keep='last').sort_values('valid_bjt')
        full_idx = pd.date_range(g['valid_bjt'].min(), g['valid_bjt'].max(),
                                 freq='15min')
        base_nwp = g.set_index('valid_bjt')[
            ['nwp_globalirrad', 'nwp_poa', 'cosz']]
        sg = base_nwp.reindex(full_idx)
        cg = pd.DataFrame(index=full_idx)
        cg['ghi_roll3_mean'] = sg['nwp_globalirrad'].rolling(
            w_s, center=True, min_periods=1).mean()
        ghi_l = sg['nwp_globalirrad'].rolling(
            w_l, center=True, min_periods=1).mean()
        cg['ghi_roll7_mean'] = ghi_l
        cg['ghi_grad_2slot'] = (
            sg['nwp_globalirrad'].shift(-1) - sg['nwp_globalirrad'].shift(1)
        ) / 2.0
        cg['poa_roll7_mean'] = sg['nwp_poa'].rolling(
            w_l, center=True, min_periods=1).mean()
        cg['kt_roll7_mean'] = ghi_l / (1361.0 * sg['cosz'])
        cg['valid_bjt'] = full_idx
        cg['station'] = stn
        ctx_parts.append(cg.reset_index(drop=True))

    ctx_all = pd.concat(ctx_parts, ignore_index=True)
    st = st.merge(ctx_all, on=['station', 'valid_bjt'], how='left',
                  validate='one_to_one')
    # Apply the exact primary daytime sample rule (14 base features finite).
    cosz_floor = float(np.cos(np.deg2rad(
        float(cfg['protocol']['daytime_zenith_deg']))))
    st = st[st['cosz'] > cosz_floor].copy()
    st = st[st['y'].notna()].copy()
    numeric = ['y', 'cap_mw', *pvc.FULL_FEATS]
    st = st[np.isfinite(st[numeric]).all(axis=1)].copy()
    return st.reset_index(drop=True)


def main() -> None:
    """Run 2x2 feature ablation across fixed seeds into new directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out-dir', type=Path, default=REPORTS / 'improve_feat_ablation')
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument('--base-tag', default='business_day_ahead')
    args = parser.parse_args()
    out_root = args.out_dir
    if out_root.exists():
        raise SystemExit(f'Refusing to overwrite {out_root}')

    t_start = time.time()
    cfg = pvc._load_config(CASE_DIR / 'config.yaml')
    fcfg = cfg['improve_feat']
    phys_cols = list(fcfg['phys_cols'])
    ctx_cols = list(fcfg['ctx_cols'])
    fsets = {
        'f_base': list(pvc.FULL_FEATS),
        'f_phys': list(pvc.FULL_FEATS) + phys_cols,
        'f_ctx': list(pvc.FULL_FEATS) + ctx_cols,
        'f_phys_ctx': list(pvc.FULL_FEATS) + phys_cols + ctx_cols,
    }
    st = _build_augmented(cfg)
    bpath = pvc._prediction_path(cfg, args.base_tag)
    if not bpath.is_file():
        raise FileNotFoundError(
            f'{bpath} missing; run pvod_forecast.py '
            f'--tag {args.base_tag} --embargo-hours 16 first')
    base = pd.read_parquet(bpath)
    base['valid_bjt'] = pd.to_datetime(base['valid_bjt'])
    embargo = float(cfg['protocol']['business_embargo_hours']) / 24.0
    folds = pvc._make_folds(st, cfg['protocol'], embargo, args.limit_folds)
    seeds = [int(s) for s in fcfg['seeds']]
    if args.limit_folds > 0:
        seeds = seeds[:1]

    out_root.mkdir(parents=True, exist_ok=False)
    all_summaries = {}

    for seed in seeds:
        print(f'=== Running feature ablation seed={seed} ===', flush=True)
        recs = []
        for i, (_, fold) in enumerate(folds.iterrows(), start=1):
            t0 = time.time()
            group = st.loc[st['station'] == fold['station']]
            train = group.loc[
                group['valid_bjt'] < pd.Timestamp(fold['train_cut_bjt'])]
            test = group.loc[group['month'] == fold['month']]
            rec = test[['station', 'valid_bjt']].copy()
            rec['fold'] = str(fold['fold'])
            for fs_name, feats in fsets.items():
                model, _ = pvc._fit_lgb(train, feats, cfg, seed)
                p = np.clip(
                    model.predict(test[feats]).astype('float64'),
                    0.0, test['cap_mw'].to_numpy('float64'))
                rec[fs_name] = p
            recs.append(rec)
            if i == 1 or i % 10 == 0 or i == len(folds):
                print(f'  seed={seed} [{i}/{len(folds)}] '
                      f'{fold["fold"]} time={time.time() - t0:.2f}s',
                      flush=True)

        # Merge onto base for y/cap and exact primary row order on full runs.
        keep_b = ['station', 'valid_bjt', 'y', 'cap_mw', 'day', 'month',
                  'tod', 'cosz', 'nwp_globalirrad', 'lgbm_full',
                  'linear_sw_cosz']
        merged = pd.concat(recs, ignore_index=True).merge(
            base[keep_b], on=['station', 'valid_bjt'],
            how='left', validate='one_to_one')
        for fs_name in fsets:
            assert np.isfinite(merged[fs_name]).all(), f'non-finite {fs_name}'
        n_expected = int(cfg['stage_diag']['expected_primary_rows'])
        if len(merged) == n_expected and args.limit_folds == 0:
            # Strict reproduction check for f_base under main seed.
            base_lgb = merged['lgbm_full'].to_numpy('float64')
            diff_max = float(np.max(np.abs(
                merged['f_base'].to_numpy('float64') - base_lgb)))
            if seed == int(cfg['seed']):
                print(f'f_base vs tracked lgbm_full max abs diff: '
                      f'{diff_max:.3e} MW', flush=True)
                assert diff_max < 1e-6, 'f_base does not reproduce lgbm_full'
        else:
            diff_max = float('nan')

        seed_dir = out_root / f'seed_{seed}'
        seed_dir.mkdir(parents=True, exist_ok=False)
        models = ['lgbm_full', 'linear_sw_cosz', 'f_base', 'f_phys',
                  'f_ctx', 'f_phys_ctx']
        ov = pd.DataFrame([{'model': m, **core_metrics.basic_metrics(merged, m)}
                           for m in models])
        ci, con = core_boot.paired_bootstrap(
            merged, int(cfg['protocol']['n_bootstrap']),
            int(cfg['protocol']['bootstrap_seed']), models,
            bases=['lgbm_full', 'f_base', 'linear_sw_cosz'])
        ci = ci.merge(ov[['model', 'nrmse_cap_pct']], on='model', how='left')
        merged.to_parquet(seed_dir / 'predictions.parquet', index=False)
        ov.to_csv(seed_dir / 'metrics_overall.csv', index=False)
        ci.to_csv(seed_dir / 'bootstrap_nrmse.csv', index=False)
        con.to_csv(seed_dir / 'bootstrap_contrast.csv', index=False)

        # Paired bootstrap against f_base specifically for new feature sets.
        _, con_fs = core_boot.paired_bootstrap(
            merged, int(cfg['protocol']['n_bootstrap']),
            int(cfg['protocol']['bootstrap_seed']),
            ['f_base', 'f_phys', 'f_ctx', 'f_phys_ctx', 'lgbm_full'],
            bases=['f_base'])
        con_fs.to_csv(seed_dir / 'contrast_vs_f_base.csv', index=False)
        ssum = {
            'seed': seed, 'n_rows': int(len(merged)),
            'n_folds': int(merged['fold'].nunique()),
            'f_base_max_abs_diff_vs_lgbm_full_mw': diff_max,
            'nrmse': ov.set_index('model')['nrmse_cap_pct'].to_dict(),
            'contrast_vs_f_base': con_fs.to_dict(orient='records'),
        }
        all_summaries[str(seed)] = ssum
        print(f'Seed {seed} nRMSE:', {k: round(v, 4)
                                     for k, v in ssum['nrmse'].items()},
              flush=True)

    # Multi-seed summary comparing mean predictions and per-seed paired diffs.
    ms_table = []
    for fs_name in ['f_phys', 'f_ctx', 'f_phys_ctx']:
        for seed in seeds:
            s = all_summaries[str(seed)]
            ms_table.append({
                'model': fs_name, 'seed': seed,
                'nrmse': s['nrmse'][fs_name],
                'f_base_nrmse': s['nrmse']['f_base'],
                'lgbm_full_ref_nrmse': s['nrmse']['lgbm_full'],
            })
    ms_df = pd.DataFrame(ms_table)
    ms_df.to_csv(out_root / 'per_seed_summary.csv', index=False)
    (out_root / 'feature_ablation_summary.json').write_text(
        json.dumps({
            'seeds': seeds, 'fsets': fsets,
            'per_seed': all_summaries,
            'elapsed_total_sec': round(time.time() - t_start, 1),
            'leakage_guards': [
                'Only NWP forecasts, cosz/geometry and metadata tilt/capacity '
                'used.',
                'All rolling/shift features computed on NWP columns only '
                '(no y/LMD).',
                'LGBM hyperparameters and internal early stopping unchanged '
                'from pvc._fit_lgb.',
                'Test frame identical to primary 105,083 daytime rows.',
            ],
        }, ensure_ascii=False, indent=2, default=float) + '\n',
        encoding='utf-8')
    print('Done feature ablation in',
          round(time.time() - t_start, 1), 's', flush=True)


if __name__ == '__main__':
    main()
