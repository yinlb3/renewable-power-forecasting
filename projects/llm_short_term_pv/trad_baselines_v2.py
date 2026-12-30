# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""Unified-protocol traditional baselines (LGBM/Ridge/climatology/persist).

Both protocols (per_station, global_calendar) use the same feature
construction as the deep models: scaled 18-dim NWP/solar/PoA features
(from the bundle) + 8-dim site vector + station one-hot + slot sin/cos.
Fit on train-split daytime rows only. Seeds: one model per seed for the
stochastic learner (LGBM); ridge/climatology/persistence are deterministic
and repeated over the same 5 seeds for a uniform table layout.

Usage:
  python -X utf8 projects/llm_short_term_pv/trad_baselines_v2.py \
      --protocol per_station \
      --out projects/llm_short_term_pv/reports/extensions/trad_v2_per_station
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.bundle import build_data_bundle
from src.config import apply_overrides, load_config
from src.metrics_eval import compute_overall, flatten_predictions

_P = Path(__file__).resolve().parent
SEEDS = [20261222, 261230, 27, 823, 9102]
MODELS = ['trad_climatology', 'trad_persistence', 'trad_ridge', 'trad_lgbm']


def _design(ds, stations: list[str], spd: int) -> np.ndarray:
    x = ds._x
    n, L, _ = x.shape
    site = np.broadcast_to(ds._site[:, None, :], (n, L, ds._site.shape[1]))
    oh = np.zeros((n, L, len(stations)), dtype=np.float32)
    st = ds.meta_arrays()['station']
    idx = {s: i for i, s in enumerate(stations)}
    for i in range(n):
        oh[i, :, idx[str(st[i])]] = 1.0
    slot = np.arange(L)[None, :].repeat(n, 0)
    ang = 2 * np.pi * slot / spd
    feats = np.concatenate(
        [x, site, oh, np.sin(ang)[..., None], np.cos(ang)[..., None]], axis=2)
    return feats.astype(np.float32)


def _rows(ds, stations, spd):
    m = ds._m > 0.5
    x = _design(ds, stations, spd)[m]
    y = ds._y[m].astype(np.float64)
    return x, y


def _climatology(bundle, stations, spd, cfg):
    """Per-station train-split slot mean of unit power."""
    from src.datasets import load_pvod_grids
    from src.sampling import compute_day_splits
    grids, _ = load_pvod_grids(cfg)
    splits = compute_day_splits(grids, cfg)
    slot_mean = {}
    for s in stations:
        g = grids[s]
        mu = np.zeros(spd, dtype=np.float32)
        for sl in range(spd):
            ys = [g._yu[p, sl] for p in splits['train'][s]
                  if g._mask[p, sl] > 0.5]
            mu[sl] = float(np.mean(ys)) if ys else 0.0
        slot_mean[s] = mu
    return slot_mean, grids


def _clim_pred(ds, slot_mean, spd):
    meta = ds.meta_arrays()
    L = ds._x.shape[1]
    pred = np.zeros((len(ds), L), dtype=np.float32)
    for i in range(len(ds)):
        s = str(meta['station'][i])
        pred[i] = np.tile(slot_mean[s], L // spd + 1)[:L]
    return pred


def _persist_pred(ds, grids, spd, cfg):
    """Same-slot last observed value strictly before cutoff (no leak)."""
    meta = ds.meta_arrays()
    gap = int(round(float(cfg['data']['history_cutoff_gap_hours']) * 60 /
                    float(cfg['data']['freq_minutes'])))
    L = ds._x.shape[1]
    pred = np.zeros((len(ds), L), dtype=np.float32)
    for i in range(len(ds)):
        s = str(meta['station'][i])
        g = grids[s]
        d0 = g._days.index(str(meta['day'][i][0]))
        cutoff = d0 * spd - gap
        for t in range(L):
            off, slot = divmod(t, spd)
            for j in range(1, 30):
                cand = d0 + off - j
                if cand < 0:
                    break
                if (cand * spd + slot < cutoff and
                        g._mask[cand, slot] > 0.5):
                    pred[i, t] = min(float(g._yu[cand, slot]),
                                     float(cfg['target']['u_max']))
                    break
    return pred


def main() -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', required=True,
                    choices=['per_station', 'global_calendar'])
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(_P / 'config.yaml')
    ov = {'estimates': {'enabled': False}, 'metrics': {'n_boot': 0},
          'training': {'seeds': SEEDS}}
    if args.protocol == 'global_calendar':
        ov['split'] = {'mode': 'global_calendar'}
    cfg = apply_overrides(cfg, ov)
    cfg_p = apply_overrides(cfg, {'metrics': {'n_boot': 2000}})
    bundle = build_data_bundle(cfg)
    spd = int(cfg['protocol']['steps_per_day'])
    stations = sorted(set(bundle.test.meta_arrays()['station'].tolist()))
    slot_mean, grids = _climatology(bundle, stations, spd, cfg)
    Xtr, ytr = _rows(bundle.train, stations, spd)
    Xte, _ = _rows(bundle.test, stations, spd)
    print(f'[{args.protocol}] train rows {Xtr.shape} test rows {Xte.shape}',
          flush=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    # ridge closed-form (sklearn Ridge hangs on this machine)
    Xd = np.concatenate([Xtr.astype(np.float64),
                         np.ones((len(Xtr), 1))], axis=1)
    a = Xd.T @ Xd + 1.0 * np.eye(Xd.shape[1])
    w = np.linalg.solve(a, Xd.T @ ytr)
    Xde = np.concatenate([Xte.astype(np.float64),
                          np.ones((len(Xte), 1))], axis=1)
    pred_ridge = np.zeros((len(bundle.test), bundle.test.horizon_len),
                          dtype=np.float32)
    pred_ridge[bundle.test._m > 0.5] = np.clip(
        Xde @ w, 0, float(cfg['target']['u_max']))
    pred_clim = _clim_pred(bundle.test, slot_mean, spd)
    pred_pers = _persist_pred(bundle.test, grids, spd, cfg)
    from lightgbm import LGBMRegressor
    fnames = [f'f{i}' for i in range(Xtr.shape[1])]
    long_parts, mrows, crows, timing = [], [], [], []
    for seed in SEEDS:
        t0 = time.time()
        lgb = LGBMRegressor(
            n_estimators=400, learning_rate=0.08, num_leaves=63,
            min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, max_bin=127, random_state=int(seed),
            n_jobs=16, verbose=-1, feature_name=fnames)
        lgb.fit(pd.DataFrame(Xtr, columns=fnames), ytr)
        pred_lgb = np.zeros((len(bundle.test), bundle.test.horizon_len),
                            dtype=np.float32)
        pred_lgb[bundle.test._m > 0.5] = np.clip(
            lgb.predict(pd.DataFrame(Xte, columns=fnames)), 0,
            float(cfg['target']['u_max']))
        fr = {
            'trad_climatology': flatten_predictions(
                bundle.test, pred_clim, 'trad_climatology', cfg),
            'trad_persistence': flatten_predictions(
                bundle.test, pred_pers, 'trad_persistence', cfg),
            'trad_ridge': flatten_predictions(
                bundle.test, pred_ridge, 'trad_ridge', cfg),
            'trad_lgbm': flatten_predictions(
                bundle.test, pred_lgb, 'trad_lgbm', cfg),
        }
        from src.metrics_eval import merge_model_predictions
        mg = merge_model_predictions(fr, MODELS)
        parts = mg.melt(
            id_vars=['station', 'day', 'slot', 'y', 'cap_mw', 'cs_index',
                     'lead_day'],
            value_vars=MODELS, var_name='model', value_name='pred')
        parts['seed'] = seed
        long_parts.append(parts)
        if seed == SEEDS[0]:
            # feature names for the gain report
            imp = pd.DataFrame({
                'feature': fnames,
                'importance': lgb.booster_.feature_importance('gain')})
            imp.to_csv(out / 'lgbm_importance_gain.csv', index=False)
        tables = compute_overall(mg, MODELS, cfg_p,
                                 primary='trad_climatology')
        o = tables['overall'].copy()
        o['seed'] = seed
        mrows.append(o)
        c = tables['contrasts'].copy()
        c['seed'] = seed
        crows.append(c)
        timing.append({'protocol': args.protocol, 'seed': seed,
                       'fit_seconds': float(time.time() - t0),
                       'ridge_seconds': 0.0, 'n_train_rows': int(len(Xtr))})
        print(f'[{args.protocol}] s{seed} nrmse: ' + ', '.join(
            f'{m}={float(o.set_index("model").loc[m, "nrmse_cap_pct"]):.3f}'
            for m in MODELS), flush=True)
    pd.concat(long_parts, ignore_index=True).to_parquet(
        out / 'trad_preds_long.parquet', index=False)
    mdf = pd.concat(mrows, ignore_index=True)
    mdf.to_csv(out / 'metrics_overall.csv', index=False)
    summ = mdf.groupby('model')['nrmse_cap_pct'].agg(
        ['mean', 'std', 'count']).reset_index()
    summ['mae_mw'] = mdf.groupby('model')['mae_mw'].mean().values
    summ['r2'] = mdf.groupby('model')['r2'].mean().values
    summ.sort_values('mean').to_csv(out / 'metrics_summary.csv', index=False)
    pd.concat(crows, ignore_index=True).to_csv(
        out / 'contrasts_seedwise.csv', index=False)
    pd.DataFrame(timing).to_csv(out / 'timing.csv', index=False)
    (out / 'meta.json').write_text(json.dumps(
        {'protocol': args.protocol, 'seeds': SEEDS, 'models': MODELS,
         'features': {'x_dim': int(Xtr.shape[1])}}, indent=2),
        encoding='utf-8')
    print('TRAD_DONE', args.protocol, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
