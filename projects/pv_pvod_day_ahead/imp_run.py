# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-28
# @author yinlb
"""Controlled improvement and factor-ablation experiments on PVOD.

All models are evaluated on the exact primary daytime frame (87 folds,
105,083 rows) and business cutoff (train_cut = month start - 16 h).
Pre-declared variants (no test-set selection):
  imp_mos      : lgbm_full + inner-OOF binned shrinkage MOS bias correction
  imp_cs       : LGBM trained on Haurwitz clear-sky envelope ratio target
  imp_cs_mos   : imp_cs + the same inner-OOF MOS correction (2x2 factor combo)
  imp_blend    : inner time-ordered validation convex blend of lgbm_full
                 and linear_sw_cosz (grid weight learned on inner val only)
Factor interactions (MOS x clear-sky target) are computed with paired
day-cluster bootstrap using the exact primary seed. Writes only to a new
non-existing output directory.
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
REPORTS = ROOT / 'projects/pv_pvod_day_ahead/reports'
DEFAULT_OUT = REPORTS / 'improve_ablation_business_day_ahead'


def _load_mod(name: str, path: Path):
    """Load module by file path without modifying sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pvc = _load_mod('pvc_imp_run', CASE_DIR / 'pvod_forecast.py')
core_metrics = _load_mod('cm_imp_run', CORE_DIR / 'metrics.py')


def _ols_line(train: pd.DataFrame, test: pd.DataFrame,
              feats: list[str]) -> np.ndarray:
    """Closed-form OLS with clip, matching pvc._ols_predict."""
    _, p_test = pvc._ols_predict(train, test, feats)
    return p_test


def _clear_env_mw(df: pd.DataFrame, icfg: dict) -> np.ndarray:
    """Deterministic Haurwitz clear-sky GHI envelope mapped to MW."""
    cosz = df['cosz'].to_numpy('float64')
    a = float(icfg['haurwitz_a'])
    b = float(icfg['haurwitz_b'])
    ghi_cs = a * cosz * np.exp(-b / cosz)
    # Map 1000 W/m2 to 1 per-unit of nameplate capacity.
    p_env = df['cap_mw'].to_numpy('float64') * (ghi_cs / 1000.0)
    return np.maximum(p_env, 1e-3 * df['cap_mw'].to_numpy('float64'))


def _fit_cs_predict(train: pd.DataFrame, test: pd.DataFrame,
                    cfg: dict, icfg: dict, seed: int) -> np.ndarray:
    """Train the unchanged LGBM pipeline on clear-sky ratio target."""
    env_tr = _clear_env_mw(train, icfg)
    env_te = _clear_env_mw(test, icfg)
    k_tr = train['y'].to_numpy('float64') / env_tr
    tr_df = train.copy()
    tr_df['y'] = k_tr
    model, _ = pvc._fit_lgb(tr_df, pvc.FULL_FEATS, cfg, seed)
    k_hat = model.predict(test[pvc.FULL_FEATS]).astype('float64')
    k_hat = np.clip(
        k_hat, float(icfg['cs_k_clip_low']), float(icfg['cs_k_clip_high']))
    pred = k_hat * env_te
    return np.clip(pred, 0.0, test['cap_mw'].to_numpy('float64'))


def _mos_correct(p_oof_val: np.ndarray, y_val: np.ndarray,
                 ghi_val: np.ndarray, p_test: np.ndarray,
                 ghi_test: np.ndarray, cap_test: np.ndarray,
                 icfg: dict) -> tuple[np.ndarray, dict]:
    """Binned shrinkage MOS from inner-OOF residuals only (zero leakage)."""
    n_bins = int(icfg['mos_n_bins'])
    prior_n = float(icfg['mos_shrink_pseudo_count'])
    max_frac = float(icfg['mos_max_abs_cap_frac'])
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(ghi_val, qs))
    b_val = np.searchsorted(edges, ghi_val, side='right')
    b_test = np.searchsorted(edges, ghi_test, side='right')
    n_eff = len(edges) + 1
    r_global = float(np.mean(y_val - p_oof_val))
    deltas = np.zeros(n_eff, dtype='float64')
    bin_counts = []
    cap_ref = float(np.mean(cap_test))
    lim = max_frac * cap_ref
    for j in range(n_eff):
        m = b_val == j
        cnt = int(m.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            r_bin = float(np.mean(y_val[m] - p_oof_val[m]))
            d = (cnt * r_bin + prior_n * r_global) / (cnt + prior_n)
        else:
            d = r_global
        deltas[j] = float(np.clip(d, -lim, lim))
    pred = np.clip(p_test + deltas[b_test],
                   0.0, cap_test)
    return pred, {
        'mos_global_resid_mw': r_global,
        'mos_bin_deltas_mw': [round(float(x), 4) for x in deltas],
        'mos_bin_counts': bin_counts,
    }


def _inner_parts(train: pd.DataFrame,
                 icfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Chronological inner train/val split by target day."""
    days = np.sort(train['day'].unique())
    n_cut = int(len(days) * float(icfg['inner_train_frac']))
    min_d = int(icfg['inner_min_days'])
    if n_cut < min_d or (len(days) - n_cut) < 2:
        return train, train.iloc[0:0], False
    cut_day = days[n_cut]
    a = train.loc[train['day'] < cut_day]
    b = train.loc[train['day'] >= cut_day]
    return a, b, True


def _predict_fold(train: pd.DataFrame, test: pd.DataFrame,
                  cfg: dict, icfg: dict, seed: int,
                  base_lgb: np.ndarray,
                  base_lin: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """Compute pre-declared variants for one fold."""
    cap_test = test['cap_mw'].to_numpy('float64')
    ghi_test = test['nwp_globalirrad'].to_numpy('float64')
    imp_cs = _fit_cs_predict(train, test, cfg, icfg, seed)
    a_in, b_in, ok = _inner_parts(train, icfg)
    if ok:
        # Inner OOF predictions from models fitted on inner train A only.
        m_lgb_in, _ = pvc._fit_lgb(a_in, pvc.FULL_FEATS, cfg, seed)
        p_lgb_oof = np.clip(
            m_lgb_in.predict(b_in[pvc.FULL_FEATS]).astype('float64'),
            0.0, b_in['cap_mw'].to_numpy('float64'))
        _, p_lin_oof = pvc._ols_predict(
            a_in, b_in, ['nwp_globalirrad', 'cosz'])
        p_cs_oof = _fit_cs_predict(a_in, b_in, cfg, icfg, seed)
        y_b = b_in['y'].to_numpy('float64')
        ghi_b = b_in['nwp_globalirrad'].to_numpy('float64')
        cap_b = b_in['cap_mw'].to_numpy('float64')

        # MOS corrections (unbiased inner-OOF residuals).
        imp_mos, mos_info = _mos_correct(
            p_lgb_oof, y_b, ghi_b, base_lgb, ghi_test, cap_test, icfg)
        imp_cs_mos, _ = _mos_correct(
            p_cs_oof, y_b, ghi_b, imp_cs, ghi_test, cap_test, icfg)

        # Convex blend weight learned on inner validation B only.
        w_grid = [float(w) for w in icfg['blend_w_grid']]
        scores = []
        for w in w_grid:
            pb = w * p_lgb_oof + (1.0 - w) * p_lin_oof
            scores.append(float(np.sqrt(np.mean(((pb - y_b) / cap_b) ** 2))))
        best_i = int(np.argmin(scores))
        w_best = w_grid[best_i]
    else:
        imp_mos = base_lgb.copy()
        imp_cs_mos = imp_cs.copy()
        w_best = float(icfg['blend_fallback_w'])
        mos_info = {'mos_global_resid_mw': 0.0, 'mos_bin_deltas_mw': [],
                    'mos_bin_counts': []}

    imp_blend = np.clip(w_best * base_lgb + (1.0 - w_best) * base_lin,
                        0.0, cap_test)
    out = {
        'imp_mos': imp_mos,
        'imp_cs': imp_cs,
        'imp_cs_mos': imp_cs_mos,
        'imp_blend': imp_blend,
    }
    info = {
        'inner_ok': bool(ok),
        'n_inner_train_rows': int(len(a_in)),
        'n_inner_val_rows': int(len(b_in)),
        'blend_w_lgb': float(w_best),
        'blend_fallback_used': bool(not ok),
        **mos_info,
    }
    return out, info


def _paired_contrasts(res: pd.DataFrame, models: list[str],
                      bases: list[str], n_boot: int,
                      seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired bootstrap using the frozen project implementation."""
    return core_boot.paired_bootstrap(res, n_boot, seed, models, bases=bases)


def _factor_interaction(res: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Bootstrap CI for (cs_mos - cs) - (mos - full) with same resamples."""
    cluster = res['day'].astype(str)
    cols = ['lgbm_full', 'imp_mos', 'imp_cs', 'imp_cs_mos']
    squared = pd.DataFrame({
        m: ((res[m] - res['y']) / res['cap_mw']) ** 2 for m in cols
    })
    squared['cluster'] = cluster.to_numpy()
    sums = squared.groupby('cluster')[cols].sum()
    counts = res.groupby(cluster)['y'].size()
    n_clusters = len(sums)
    weights = np.zeros((n_boot, n_clusters), dtype='float32')
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        weights[b] = np.bincount(
            rng.integers(0, n_clusters, size=n_clusters),
            minlength=n_clusters)
    boot_sum = weights @ sums.to_numpy('float64')
    boot_n = weights @ counts.to_numpy('float64')
    nrm = np.sqrt(boot_sum / boot_n[:, None]) * 100.0
    # Order: lgbm_full=0, imp_mos=1, imp_cs=2, imp_cs_mos=3
    mos_effect_nocs = nrm[:, 1] - nrm[:, 0]
    mos_effect_cs = nrm[:, 3] - nrm[:, 2]
    cs_effect_nomos = nrm[:, 2] - nrm[:, 0]
    cs_effect_mos = nrm[:, 3] - nrm[:, 1]
    inter = mos_effect_cs - mos_effect_nocs

    def _summ(arr: np.ndarray) -> dict:
        return {
            'mean_pp': float(np.mean(arr)),
            'ci_low': float(np.percentile(arr, 2.5)),
            'ci_high': float(np.percentile(arr, 97.5)),
        }

    return {
        'mos_effect_without_cs': _summ(mos_effect_nocs),
        'mos_effect_with_cs': _summ(mos_effect_cs),
        'cs_effect_without_mos': _summ(cs_effect_nomos),
        'cs_effect_with_mos': _summ(cs_effect_mos),
        'interaction_cs_x_mos': _summ(inter),
    }


core_boot = _load_mod('cb_imp_run', CORE_DIR / 'bootstrap.py')


def main() -> None:
    """Run pre-declared factor ablation into a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--base-tag', default='business_day_ahead')
    args = parser.parse_args()
    out_dir = args.out_dir
    if out_dir.exists():
        raise SystemExit(f'Refusing to overwrite existing dir: {out_dir}')

    t_start = time.time()
    cfg = pvc._load_config(CASE_DIR / 'config.yaml')
    icfg = cfg['improve']
    seed = int(args.seed if args.seed is not None else cfg['seed'])
    data = pvc._load_data(cfg)
    embargo = float(cfg['protocol']['business_embargo_hours']) / 24.0
    folds = pvc._make_folds(data, cfg['protocol'], embargo, args.limit_folds)
    bpath = pvc._prediction_path(cfg, args.base_tag)
    if not bpath.is_file():
        raise FileNotFoundError(
            f'{bpath} missing; run pvod_forecast.py '
            f'--tag {args.base_tag} --embargo-hours 16 first')
    base = pd.read_parquet(bpath)
    base['valid_bjt'] = pd.to_datetime(base['valid_bjt'])

    print(f'Improve ablation start folds={len(folds)} seed={seed} '
          f'base_tag={args.base_tag}', flush=True)
    parts = []
    infos = []
    for i, (_, fold) in enumerate(folds.iterrows(), start=1):
        t0 = time.time()
        group = data.loc[data['station'] == fold['station']]
        train_cut = pd.Timestamp(fold['train_cut_bjt'])
        train = group.loc[group['valid_bjt'] < train_cut]
        test = group.loc[group['month'] == fold['month']].copy()
        test = test.sort_values('valid_bjt')
        test_keys = pd.MultiIndex.from_frame(test[['station', 'valid_bjt']])
        b_sub = base.loc[
            (base['station'] == fold['station'])
            & (base['month'] == fold['month'])
        ].set_index(['station', 'valid_bjt'])
        b_aligned = b_sub.loc[test_keys]
        lgb_arr = b_aligned['lgbm_full'].to_numpy('float64')
        lin_arr = b_aligned['linear_sw_cosz'].to_numpy('float64')

        new_pred, info = _predict_fold(
            train, test, cfg, icfg, seed, lgb_arr, lin_arr)
        keep_cols = ['station', 'valid_bjt', 'day', 'month', 'tod',
                     'y', 'cap_mw', 'cosz', 'nwp_globalirrad']
        part = test[keep_cols].copy()
        for m in pvc.MODELS:
            if m in b_aligned.columns:
                part[m] = b_aligned[m].to_numpy('float64')
        for k, v in new_pred.items():
            part[k] = v
        part['fold'] = fold['fold']
        parts.append(part)
        infos.append({
            'fold': fold['fold'], 'station': fold['station'],
            'month': fold['month'],
            'elapsed_sec': round(time.time() - t0, 2), **info})
        if i == 1 or i % 10 == 0 or i == len(folds):
            print(f'[{i}/{len(folds)}] {fold["fold"]} '
                  f'w_lgb={info["blend_w_lgb"]:.2f} '
                  f'time={time.time()-t0:.2f}s', flush=True)

    res = pd.concat(parts, ignore_index=True)
    if args.limit_folds == 0:
        # Merge onto exact base order for strict sample alignment.
        ordered_keys = base[['station', 'valid_bjt']].copy()
        new_cols = ['imp_mos', 'imp_cs', 'imp_cs_mos', 'imp_blend']
        res_idx = res.set_index(['station', 'valid_bjt'])
        res = base.merge(
            res_idx[new_cols].reset_index(),
            on=['station', 'valid_bjt'], how='left', validate='one_to_one',
        )
        n_expected = int(cfg['stage_diag']['expected_primary_rows'])
        if len(res) != n_expected or res[new_cols].isna().any().any():
            raise AssertionError('improvement predictions do not cover frame')

    models = [
        'lgbm_full', 'lgbm_phys', 'linear_sw_cosz', 'lgbm_swdown',
        'imp_mos', 'imp_cs', 'imp_cs_mos', 'imp_blend',
    ]
    out_dir.mkdir(parents=True, exist_ok=False)
    res.to_parquet(out_dir / 'predictions.parquet', index=False)
    pd.DataFrame(infos).to_csv(out_dir / 'fold_summary.csv', index=False)

    is_full = args.limit_folds == 0
    ci, contrast = _paired_contrasts(
        res, models, ['lgbm_full', 'linear_sw_cosz'],
        int(cfg['protocol']['n_bootstrap']),
        int(cfg['protocol']['bootstrap_seed']),
    )
    ov = pd.DataFrame([
        {'model': m, **core_metrics.basic_metrics(res, m)} for m in models
    ])
    ci = ci.merge(ov[['model', 'nrmse_cap_pct']], on='model', how='left')
    ov.to_csv(out_dir / 'metrics_overall.csv', index=False)
    ci.to_csv(out_dir / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(out_dir / 'bootstrap_contrast.csv', index=False)

    # Per-station and per-month and exogenous cs-bin metrics.
    by_st = core_metrics.grouped_metrics(
        res, ['station'],
        ['lgbm_full', 'imp_mos', 'imp_cs', 'imp_cs_mos', 'imp_blend'])
    by_mo = core_metrics.grouped_metrics(
        res, ['month'],
        ['lgbm_full', 'imp_mos', 'imp_cs', 'imp_cs_mos', 'imp_blend'])
    by_st.to_csv(out_dir / 'metrics_by_station.csv', index=False)
    by_mo.to_csv(out_dir / 'metrics_by_month.csv', index=False)

    cs_floor = float(np.cos(np.deg2rad(
        float(cfg['protocol']['daytime_zenith_deg']))))
    cs_edges = [
        float(x) for x in cfg['stage_diag']['cs_bin_edges']]
    res_cs = res.copy()
    cs_idx_val = res_cs['nwp_globalirrad'] / (
        1361.0 * res_cs['cosz'].clip(lower=cs_floor))
    res_cs['cs_bin'] = pd.cut(
        cs_idx_val, bins=[-np.inf, *cs_edges, np.inf],
        labels=['cs_index<0.4', 'cs_index_0.4-0.75', 'cs_index>0.75'])
    st_rows = []
    for label, g in res_cs.groupby('cs_bin', observed=True):
        _, sub_con = core_boot.paired_bootstrap(
            g, int(cfg['protocol']['n_bootstrap']),
            int(cfg['protocol']['bootstrap_seed']), models,
            bases=['lgbm_full', 'linear_sw_cosz'],
        )
        sub_con = sub_con.copy()
        sub_con.insert(0, 'group', str(label))
        st_rows.append(sub_con)
    pd.concat(st_rows, ignore_index=True).to_csv(
        out_dir / 'cs_strata_contrast.csv', index=False)

    inter = _factor_interaction(
        res, int(cfg['protocol']['n_bootstrap']),
        int(cfg['protocol']['bootstrap_seed']),
    )
    summary = {
        'tag': out_dir.name, 'seed': seed, 'base_tag': args.base_tag,
        'limit_folds': int(args.limit_folds),
        'n_rows': int(len(res)), 'n_folds': int(res['fold'].nunique()),
        'config_improve': icfg,
        'n_folds_inner_fallback': int(sum(
            not r['inner_ok'] for r in infos)),
        'blend_w_lgb_mean': float(np.mean([r['blend_w_lgb'] for r in infos])),
        'blend_w_lgb_median': float(
            np.median([r['blend_w_lgb'] for r in infos])),
        'blend_w_lgb_lt_1_frac': float(np.mean([
            r['blend_w_lgb'] < 1.0 for r in infos])),
        'factor_interaction': inter,
        'elapsed_total_sec': round(time.time() - t_start, 2),
        'recomputed_check': {
            m: float(100.0 * np.sqrt(np.mean(
                ((res[m] - res['y']) / res['cap_mw']) ** 2)))
            for m in [
                'lgbm_full', 'imp_mos', 'imp_cs', 'imp_cs_mos', 'imp_blend']
        },
        'leakage_guards': [
            'All LGBM models trained only on valid_bjt < train_cut_bjt '
            '(16 h embargo).',
            'MOS residuals and bin edges come only from inner chronological '
            'OOF predictions.',
            'Blend weights chosen only on inner chronological validation '
            'rows; test rows only read precomputed base predictions.',
            'Test sample frame fixed to primary 105,083 daytime rows; '
            'model list of 7 primary models untouched.',
        ],
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float) + '\n',
        encoding='utf-8')
    show_cols = ['model', 'nrmse_cap_pct', 'bias_mw']
    print(ov[show_cols].round(4).to_string(index=False), flush=True)
    print('Wrote improvement ablation to', out_dir, flush=True)


if __name__ == '__main__':
    main()
