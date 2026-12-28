# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-28
# @author yinlb
"""Deep analysis and paired seed-robustness checks for line-A improvements.

Re-trains lgbm_full under each robustness seed so seed-specific variants
are compared against same-seed lgbm_full (paired, not against a fixed
single-seed column). Writes all tables into a new directory only.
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
    """Load module from file path without changing sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pvc = _load_mod('pvc_imp_deep', CASE_DIR / 'pvod_forecast.py')
core_boot = _load_mod('cb_imp_deep', CORE_DIR / 'bootstrap.py')


def main() -> None:
    """Run line-A deep summary and multi-seed paired check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out-dir', type=Path,
        default=REPORTS / 'improve_synthesis')
    args = parser.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f'Refusing to overwrite {args.out_dir}')

    main_dir = REPORTS / 'improve_ablation_business_day_ahead'
    cfg = pvc._load_config(CASE_DIR / 'config.yaml')
    icfg = cfg['improve']
    res = pd.read_parquet(main_dir / 'predictions.parquet')

    # 1) Seed-robust paired check: retrain lgbm_full for non-main seeds.
    main_seed = int(cfg['seed'])
    seed_dirs = {
        int(s): (
            main_dir if int(s) == main_seed
            else REPORTS / f'improve_ablation_seed_{int(s)}'
        )
        for s in icfg['robustness_seeds']
    }
    seed_rows = []
    data = pvc._load_data(cfg)
    folds = pvc._make_folds(
        data, cfg['protocol'],
        float(cfg['protocol']['business_embargo_hours']) / 24.0, 0)
    for seed, sdir in seed_dirs.items():
        sres = pd.read_parquet(sdir / 'predictions.parquet')
        # For primary seed reuse exact baseline lgbm_full column.
        if seed != main_seed:
            print(f'Retraining lgbm_full for seed={seed}...', flush=True)
            lgb_map = {}
            for i, (_, fold) in enumerate(folds.iterrows(), start=1):
                group = data.loc[data['station'] == fold['station']]
                train = group.loc[
                    group['valid_bjt'] < pd.Timestamp(fold['train_cut_bjt'])]
                test = group.loc[group['month'] == fold['month']]
                model, _ = pvc._fit_lgb(train, pvc.FULL_FEATS, cfg, seed)
                p = np.clip(
                    model.predict(test[pvc.FULL_FEATS]).astype('float64'),
                    0.0, test['cap_mw'].to_numpy('float64'))
                for idx, val in zip(test.index, p):
                    lgb_map[idx] = val
                if (i + 1) % 30 == 0 or i == len(folds):
                    print(f'  seed {seed} folds {i+1}/{len(folds)}', flush=True)
            # Align predictions index to sres by (station, valid_bjt).
            lookup = pd.DataFrame({
                'station': [data.loc[k, 'station'] for k in lgb_map],
                'valid_bjt': [data.loc[k, 'valid_bjt'] for k in lgb_map],
                'lgb_seed': list(lgb_map.values()),
            })
            sres = sres.merge(lookup, on=['station', 'valid_bjt'],
                              how='left', validate='one_to_one')
        else:
            sres['lgb_seed'] = sres['lgbm_full']

        pairs = [
            ('imp_mos', 'lgb_seed'),
            ('imp_cs', 'lgb_seed'),
            ('imp_cs_mos', 'lgb_seed'),
            ('imp_blend', 'lgb_seed'),
        ]
        for m, ref in pairs:
            diff = float(100.0 * np.sqrt(np.mean(
                ((sres[m] - sres['y']) / sres['cap_mw']) ** 2))) - float(
                100.0 * np.sqrt(np.mean(
                    ((sres[ref] - sres['y']) / sres['cap_mw']) ** 2)))
            sres_sub = sres.copy()
            sres_sub['_ref_lgb'] = sres_sub[ref]
            _, con = core_boot.paired_bootstrap(
                sres_sub.rename(columns={'_ref_lgb': 'ref_lgb'}),
                int(cfg['protocol']['n_bootstrap']),
                int(cfg['protocol']['bootstrap_seed']),
                [m, 'ref_lgb'], bases=['ref_lgb'])
            r0 = con[con['contrast'] == f'{m} minus ref_lgb'].iloc[0]
            seed_rows.append({
                'seed': seed, 'variant': m, 'ref': 'lgbm_full_same_seed',
                'variant_nrmse': float(100 * np.sqrt(np.mean(
                    ((sres[m] - sres['y']) / sres['cap_mw']) ** 2))),
                'ref_nrmse': float(100 * np.sqrt(np.mean(
                    ((sres[ref] - sres['y']) / sres['cap_mw']) ** 2))),
                'diff_pp': float(r0['diff_pp']),
                'ci_low': float(r0['ci_low_pp']),
                'ci_high': float(r0['ci_high_pp']),
            })

    sdf = pd.DataFrame(seed_rows)

    # 2) Fold win rates and per-station summaries for main seed.
    cols = ['imp_mos', 'imp_cs', 'imp_cs_mos', 'imp_blend']
    wins = []
    for m in cols:
        d_fold = []
        for fld, g in res.groupby('fold'):
            e_m = 100 * np.sqrt(np.mean(((g[m] - g['y']) / g['cap_mw']) ** 2))
            e_b = 100 * np.sqrt(np.mean(
                ((g['lgbm_full'] - g['y']) / g['cap_mw']) ** 2))
            d_fold.append(float(e_m - e_b))
        wins.append({
            'variant': m, 'n_folds': len(d_fold),
            'n_folds_better_than_lgbm_full': int(sum(d < 0 for d in d_fold)),
            'mean_fold_diff_pp': float(np.mean(d_fold)),
            'median_fold_diff_pp': float(np.median(d_fold)),
        })
    wdf = pd.DataFrame(wins)

    # 3) Station-level diff vs lgbm_full (which station gains/loses).
    st_piv = []
    for stn, g in res.groupby('station'):
        row = {'station': stn, 'n': len(g)}
        for m in ['lgbm_full'] + cols:
            row[m] = float(100 * np.sqrt(np.mean(
                ((g[m] - g['y']) / g['cap_mw']) ** 2)))
        for m in cols:
            row[f'{m}_minus_full'] = row[m] - row['lgbm_full']
        st_piv.append(row)
    st_df = pd.DataFrame(st_piv)

    # 4) CS-strata wide summary (nrmse by group for each model).
    cs_floor = float(np.cos(np.deg2rad(
        float(cfg['protocol']['daytime_zenith_deg']))))
    df2 = res.copy()
    df2['cs_bin'] = pd.cut(
        df2['nwp_globalirrad'] / (1361.0 * df2['cosz'].clip(lower=cs_floor)),
        bins=[-np.inf, 0.4, 0.75, np.inf],
        labels=['cs<0.4', '0.4-0.75', 'cs>0.75'])
    cs_rows = []
    for label, g in df2.groupby('cs_bin', observed=True):
        r = {'group': str(label), 'n': len(g)}
        for m in ['lgbm_full', 'linear_sw_cosz'] + cols:
            r[m] = float(100 * np.sqrt(np.mean(
                ((g[m] - g['y']) / g['cap_mw']) ** 2)))
        cs_rows.append(r)
    cs_df = pd.DataFrame(cs_rows)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    sdf.to_csv(
        args.out_dir / 'multiseed_paired_vs_same_seed_lgb.csv', index=False)
    wdf.to_csv(args.out_dir / 'fold_win_counts.csv', index=False)
    st_df.to_csv(args.out_dir / 'station_summary_wide.csv', index=False)
    cs_df.to_csv(args.out_dir / 'cs_strata_nrmse_wide.csv', index=False)
    ms = sdf.pivot(index='variant', columns='seed', values='diff_pp')
    summary = {
        'multiseed_diff_pp_pivot': json.loads(ms.to_json(orient='index')),
        'fold_win_counts': wdf.to_dict(orient='records'),
    }
    (args.out_dir / 'improve_deep_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    print(sdf.round(4).to_string(index=False), flush=True)
    print(wdf.round(4).to_string(index=False), flush=True)
    print(cs_df.round(3).to_string(index=False), flush=True)
    print('Wrote line-A deep summary to', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
