"""Traditional non-LLM baselines on the same PVOD splits/features.

Models: tab_climatology, tab_persistence, tab_ridge, tab_lgbm.
All use only pre-cutoff/training information and the same daytime metric.
"""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'projects/llm_short_term_pv'))
import numpy as np, pandas as pd
from src.config import load_config
from src.datasets import load_pvod_grids
from src.sampling import compute_day_splits
from src.bundle import build_data_bundle
from src.metrics_eval import flatten_predictions, compute_overall

OUT = ROOT / 'projects/llm_short_term_pv/reports/extensions/traditional_baselines'
OUT.mkdir(parents=True, exist_ok=True)

def main():
    cfg = load_config(ROOT / 'projects/llm_short_term_pv/config.yaml')
    cfg['training']['learning_rate'] = 0.0005
    cfg['metrics']['n_boot'] = 2000
    seeds = [20261222, 261230, 27, 823, 9102]
    grids, site_table = load_pvod_grids(cfg)
    splits = compute_day_splits(grids, cfg)
    bundle = build_data_bundle(cfg)
    tr, va, te = bundle.train, bundle.val, bundle.test
    spd = int(cfg['protocol']['steps_per_day'])
    stations = sorted(grids.keys())
    st2idx = {s: i for i, s in enumerate(stations)}

    def design(ds):
        x = ds._x  # (N,L,F)
        N, L, F = x.shape
        site = np.broadcast_to(ds._site[:, None, :], (N, L, ds._site.shape[1]))
        oh = np.zeros((N, L, len(stations)), dtype=np.float32)
        for i in range(N):
            oh[i, :, st2idx[str(ds._station_arr[i])]] = 1.0
        slot = np.arange(L)[None, :].repeat(N, 0)
        ang = 2 * np.pi * slot / spd
        feats = np.concatenate([x, site, oh,
                                np.sin(ang)[..., None], np.cos(ang)[..., None]], axis=2)
        return feats.astype(np.float32)

    def rows(ds):
        m = ds._m > 0.5
        X = design(ds)[m]
        y = ds._y[m].astype(np.float64)
        return X, y

    Xtr, ytr = rows(tr)
    print('train rows', Xtr.shape, flush=True)

    # ---- climatology & persistence predictions ----
    day2pos = {s: {d: i for i, d in enumerate(grids[s]._days)} for s in stations}
    slot_mean = {}
    for s in stations:
        g = grids[s]
        tr_days = splits['train'][s]
        mu = np.zeros(spd, dtype=np.float32)
        for sl in range(spd):
            ys = [g._yu[p, sl] for p in tr_days if g._mask[p, sl] > 0.5]
            mu[sl] = float(np.mean(ys)) if ys else 0.0
        slot_mean[s] = mu

    def clim_pred(ds):
        pred = np.zeros((len(ds), ds._x.shape[1]), dtype=np.float32)
        meta = ds.meta_arrays()
        L = ds._x.shape[1]
        for i in range(len(ds)):
            s = str(meta['station'][i])
            pred[i] = np.tile(slot_mean[s], L // spd + 1)[:L]
        return pred

    def persist_pred(ds):
        pred = np.zeros((len(ds), ds._x.shape[1]), dtype=np.float32)
        meta = ds.meta_arrays()
        gap_steps = int(round(float(cfg['data']['history_cutoff_gap_hours']) * 60 / cfg['data']['freq_minutes']))
        for i in range(len(ds)):
            s = str(meta['station'][i]); g = grids[s]
            d0 = g._days.index(str(meta['day'][i][0]))
            cutoff = d0 * spd - gap_steps
            L = ds._x.shape[1]
            for t in range(L):
                dayoff, slot = divmod(t, spd)
                for j in range(1, 30):
                    cand = d0 + dayoff - j
                    if cand < 0: break
                    step = cand * spd + slot
                    if step < cutoff and g._mask[cand, slot] > 0.5:
                        pred[i, t] = min(g._yu[cand, slot], cfg['target']['u_max'])
                        break
        return pred

    from src.metrics_eval import merge_model_predictions
    models = ['tab_climatology', 'tab_persistence', 'tab_ridge', 'tab_lgbm']
    p_clim = clim_pred(te)
    p_pers = persist_pred(te)
    from lightgbm import LGBMRegressor
    frames_by_seed, mrows, timing, con_all = {}, [], [], []
    for seed in seeds:
        print('seed', seed, flush=True)
        t0 = time.time()
        fd = {}
        fd['tab_climatology'] = flatten_predictions(te, p_clim, 'tab_climatology', cfg)
        fd['tab_persistence'] = flatten_predictions(te, p_pers, 'tab_persistence', cfg)
        print(' ridge...', flush=True)
        Xd = np.concatenate([Xtr.astype(np.float64), np.ones((len(Xtr), 1))], axis=1)
        A = Xd.T @ Xd + 1.0 * np.eye(Xd.shape[1]); b = Xd.T @ ytr
        w = np.linalg.solve(A, b)
        Xte, _ = rows(te)
        Xde = np.concatenate([Xte.astype(np.float64), np.ones((len(Xte), 1))], axis=1)
        pv = np.zeros((len(te), te._x.shape[1]), dtype=np.float32)
        pv[te._m > 0.5] = np.clip(Xde @ w, 0, cfg['target']['u_max'])
        fd['tab_ridge'] = flatten_predictions(te, pv, 'tab_ridge', cfg)
        print(' lgbm...', flush=True)
        lgb = LGBMRegressor(n_estimators=400, learning_rate=0.08, num_leaves=63,
                            min_child_samples=50, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.8, max_bin=127,
                            random_state=int(seed), n_jobs=16, verbose=-1,
                            feature_name=[f'f{i}' for i in range(Xtr.shape[1])])
        lgb.fit(pd.DataFrame(Xtr), ytr)
        pv2 = np.zeros((len(te), te._x.shape[1]), dtype=np.float32)
        Xte_df = pd.DataFrame(Xte, columns=[f'f{i}' for i in range(Xtr.shape[1])])
        pv2[te._m > 0.5] = np.clip(lgb.predict(Xte_df), 0, cfg['target']['u_max'])
        fd['tab_lgbm'] = flatten_predictions(te, pv2, 'tab_lgbm', cfg)
        if seed == seeds[0]:
            imp = pd.DataFrame({'feature': [f'f{i}' for i in range(Xtr.shape[1])],
                                'importance': lgb.booster_.feature_importance('gain')})
            imp.to_csv(OUT / 'lgbm_feature_importance_gain.csv', index=False)
        mg = merge_model_predictions(fd, models)
        frames_by_seed[seed] = mg.assign(seed=seed)
        timing.append({'seed': seed, 'tab_seconds': time.time() - t0,
                       'fit_seconds': 0.0})
        print('  nrmse', {m: round(float(np.sqrt(np.mean(((mg['y']-mg[m])/mg['cap_mw'])**2))*100), 3) for m in models}, flush=True)
        tables = compute_overall(mg, models, cfg, primary='tab_climatology')
        ov = tables['overall'].copy(); ov['seed'] = seed; mrows.append(ov)
        c1 = tables['contrasts'].copy(); c1['seed'] = seed; con_all.append(c1)
    df = pd.concat(frames_by_seed.values(), ignore_index=True)
    long = df.melt(id_vars=['station','day','slot','y','cap_mw','cs_index','lead_day','seed'],
                   value_vars=models, var_name='model', value_name='pred')
    long.to_parquet(OUT / 'traditional_preds_long.parquet', index=False)
    pd.DataFrame(timing).to_csv(OUT / 'timing.csv', index=False)
    mdf = pd.concat(mrows, ignore_index=True)
    mdf.to_csv(OUT / 'metrics_overall.csv', index=False)
    summ = mdf.groupby('model')['nrmse_cap_pct'].agg(['mean', 'std', 'count']).reset_index()
    summ['mae_mw'] = mdf.groupby('model')['mae_mw'].mean().values
    summ['r2'] = mdf.groupby('model')['r2'].mean().values
    summ = summ.sort_values('mean')
    summ.to_csv(OUT / 'metrics_summary.csv', index=False)
    cdf = pd.concat(con_all, ignore_index=True)
    cdf['sig'] = (cdf['ci_low_pp'] * cdf['ci_high_pp']) > 0
    cdf['better'] = cdf['diff_pp'] < 0
    cdf.to_csv(OUT / 'contrasts_vs_climatology_seedwise.csv', index=False)
    csum = cdf.groupby('contrast').agg(mean_diff_pp=('diff_pp','mean'), std_diff_pp=('diff_pp','std'),
                                        sig_seeds=('sig','sum'), better_seeds=('better','sum'), n=('seed','count')).reset_index()
    csum.to_csv(OUT / 'contrasts_summary.csv', index=False)
    print(summ.to_string(index=False), flush=True)
    print(csum.to_string(index=False), flush=True)

if __name__ == '__main__':
    main()
