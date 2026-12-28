# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-24
# @author yinlb
"""Input ablation for Cross-Unet: does historical input actually help?

Uses the official Cross_Unet class unmodified with identical architecture
(13 input channels, identical parameter count) and official training
budget (100 epochs max, patience 10, lr 1e-4, batch 128, inner val early
stopping). Ablation masks specific history channels to the training mean
(0 after StandardScaler) in BOTH training and test windows:
  full               - all 13 channels (history LMD + power + NWP)
  no_power           - history power column zeroed (other LMD kept)
  no_hist_obs        - all 7 history observation cols zeroed (LMD+power),
                       history NWP kept for correlation reference
  no_history_at_all  - all history inputs (x_enc and seq_w_nwp_hist)
                       zeroed; only target-day future NWP w_enc varies
Results go to git-ignored projects/pv_pvod_day_ahead/logs/cu_ablation/.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import cu_worker as cw

ROOT = Path(__file__).resolve().parents[3]
OLD_PARTS = ROOT / 'projects/pv_pvod_day_ahead/logs/cu_full_parts'
ABL_DIR = ROOT / 'projects/pv_pvod_day_ahead/logs/cu_ablation'
MAIN_PRED = (
    ROOT / 'projects/pv_pvod_day_ahead/data'
    / 'pvod_forecast_predictions_business_day_ahead.parquet'
)
FOLD_CSV = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'business_day_ahead/fold_summary.csv'
)
SEED = 20261222


def _gap40_train(st: pd.DataFrame, cut: pd.Timestamp, scaler: tuple) -> dict:
    """Identical window construction to original full-run fold training."""
    sh, sw = scaler
    n = len(st)
    cand = np.arange(96, n - 159, 1, dtype='int64')
    times = st['valid_bjt'].to_numpy()
    cut_np = np.datetime64(cut)
    step = np.timedelta64(15, 'm')
    ok = (
        (times[cand - 1] - times[cand - 96] == 95 * step)
        & (times[cand + 159] - times[cand + 64] == 95 * step)
        & (times[cand + 159] < cut_np)
    )
    cand = cand[ok]
    h_idx = cand[:, None] - 96 + np.arange(96)[None, :]
    t_idx = cand[:, None] + 64 + np.arange(96)[None, :]
    h_raw = st[cw.HIS_COLS].to_numpy('float64')[h_idx]
    hn_raw = st[cw.NWP_COLS].to_numpy('float64')[h_idx]
    w_raw = st[cw.NWP_COLS].to_numpy('float64')[t_idx]
    y_raw = st['power'].to_numpy('float64')[t_idx]
    finite = (
        np.isfinite(h_raw).all(axis=(1, 2))
        & np.isfinite(hn_raw).all(axis=(1, 2))
        & np.isfinite(w_raw).all(axis=(1, 2))
        & np.isfinite(y_raw).all(axis=1)
    )
    cand = cand[finite]
    h_idx, t_idx = h_idx[finite], t_idx[finite]
    h = sh.transform(st[cw.HIS_COLS].to_numpy('float64')[h_idx].reshape(
        -1, 7)).reshape(-1, 96, 7).astype('float32')
    hn = sw.transform(st[cw.NWP_COLS].to_numpy('float64')[h_idx].reshape(
        -1, 6)).reshape(-1, 96, 6).astype('float32')
    w = sw.transform(st[cw.NWP_COLS].to_numpy('float64')[t_idx].reshape(
        -1, 6)).reshape(-1, 96, 6).astype('float32')
    y = ((st['power'].to_numpy('float64')[t_idx] - sh.mean_[-1])
         / sh.scale_[-1]).astype('float32')
    tgt_first = times[cand + 64]
    tgt_last = times[cand + 159]
    order = np.argsort(tgt_first)
    split_pos = (max(1, int(len(order) * 0.9)) if len(order) >= 20
                 else len(order))
    split_t = tgt_first[order[split_pos - 1]] if len(order) >= 20 else None
    if split_t is not None:
        fit_mask = tgt_last < split_t
        val_mask = (tgt_first >= split_t) & (tgt_last < cut_np)
        if fit_mask.sum() < 10 or val_mask.sum() < 2:
            fit_mask = np.ones(len(cand), dtype=bool)
            val_mask = np.zeros(len(cand), dtype=bool)
    else:
        fit_mask = np.ones(len(cand), dtype=bool)
        val_mask = np.zeros(len(cand), dtype=bool)
    return {
        'h': h, 'hn': hn, 'w': w, 'y': y,
        'fit': fit_mask, 'val': val_mask,
    }


def _gap40_test(st: pd.DataFrame, days: list, scaler: tuple,
                test_meta: pd.DataFrame) -> tuple:
    sh, sw = scaler
    st_pre = st.drop_duplicates('valid_bjt', keep='last').set_index('valid_bjt')
    xs, ns, ws, metas = [], [], [], []
    for day in days:
        d0 = pd.Timestamp(day)
        t0 = d0 - pd.Timedelta(hours=16)
        h_grid = pd.date_range(
            t0 - pd.Timedelta(hours=24), periods=96, freq='15min')
        t_grid = pd.date_range(d0, periods=96, freq='15min')
        sub_h = st_pre.loc[st_pre.index < t0]
        hx = sub_h[cw.HIS_COLS].reindex(h_grid).ffill().fillna(
            pd.Series(sh.mean_, index=cw.HIS_COLS))
        hn = sub_h[cw.NWP_COLS].reindex(h_grid).ffill().fillna(
            pd.Series(sw.mean_, index=cw.NWP_COLS))
        w = st_pre[cw.NWP_COLS].reindex(t_grid)
        assert int(w.isna().sum().sum()) == 0
        xs.append(sh.transform(hx.to_numpy('float64')))
        ns.append(sw.transform(hn.to_numpy('float64')))
        ws.append(sw.transform(w.to_numpy('float64')))
        metas.extend(t_grid)
    return (
        np.asarray(xs, dtype='float32'),
        np.asarray(ns, dtype='float32'),
        np.asarray(ws, dtype='float32'),
        pd.to_datetime(metas),
    )


def _apply_mask(h: np.ndarray, hn: np.ndarray, mode: str) -> tuple:
    """Zero masked history channels (0 = train mean in scaled space)."""
    h = h.copy()
    hn = hn.copy()
    if mode == 'full':
        return h, hn
    if mode == 'no_power':
        h[:, :, -1] = 0.0
    elif mode == 'no_hist_obs':
        h[:] = 0.0
    elif mode == 'no_history_at_all':
        h[:] = 0.0
        hn[:] = 0.0
    else:
        raise ValueError(f'unknown mask mode {mode}')
    return h, hn


def _train_variant(win: dict, scaler: tuple, mode: str,
                   days: list, st: pd.DataFrame, test_meta: pd.DataFrame,
                   device: object, max_epochs: int, patience: int) -> tuple:
    import torch
    h_tr, hn_tr = _apply_mask(win['h'], win['hn'], mode)
    w_tr, y_tr = win['w'], win['y']
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(SEED)
    model = cw._load_model_cls()(cw._make_cfg()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.MSELoss()
    bs, max_ep = 128, max_epochs

    h_a = torch.from_numpy(h_tr).to(device)
    hn_a = torch.from_numpy(hn_tr).to(device)
    w_a = torch.from_numpy(w_tr).to(device)
    y_a = torch.from_numpy(y_tr).to(device)
    fit_idx = np.flatnonzero(win['fit'])
    val_idx = np.flatnonzero(win['val'])

    best_val, best_state, best_ep, bad = float('inf'), None, 0, 0
    t0 = time.time()
    epochs_run = 0
    for ep in range(1, max_ep + 1):
        model.train()
        perm = fit_idx[np.random.permutation(len(fit_idx))]
        for b0 in range(0, len(perm), bs):
            bi = torch.from_numpy(perm[b0:b0 + bs]).to(device)
            opt.zero_grad(set_to_none=True)
            mk = torch.zeros((len(bi), 96, 1), device=device)
            o = cw._forward_once(model, {
                'x_enc': h_a[bi], 'x_mark_dec': mk, 'w_enc': w_a[bi],
                'seq_w_nwp_hist': hn_a[bi], 'seq_x_hist': h_a[bi],
            })[:, :, -1]
            loss = loss_fn(o, y_a[bi])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss in {mode} ep {ep}')
            loss.backward()
            opt.step()
        epochs_run = ep
        if len(val_idx) > 0:
            model.eval()
            vls = []
            with torch.no_grad():
                for v0 in range(0, len(val_idx), 256):
                    vi = torch.from_numpy(val_idx[v0:v0 + 256]).to(device)
                    mk = torch.zeros((len(vi), 96, 1), device=device)
                    o = cw._forward_once(model, {
                        'x_enc': h_a[vi], 'x_mark_dec': mk, 'w_enc': w_a[vi],
                        'seq_w_nwp_hist': hn_a[vi], 'seq_x_hist': h_a[vi],
                    })[:, :, -1]
                    vls.append(float(loss_fn(o, y_a[vi]).item()) * len(vi))
            vl = sum(vls) / len(val_idx)
        else:
            vl = 0.0
        if vl < best_val - 1e-7:
            best_val, best_ep, bad = vl, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    del h_a, hn_a, w_a, y_a

    days_arr = sorted(test_meta['day'].unique().tolist())
    tx, tn, tw, tmeta = _gap40_test(st, days_arr, scaler, test_meta)
    tx, tn = _apply_mask(tx, tn, mode)
    xt = torch.from_numpy(tx).to(device)
    hnt = torch.from_numpy(tn).to(device)
    wt = torch.from_numpy(tw).to(device)
    pr = []
    with torch.no_grad():
        for i in range(0, xt.shape[0], 64):
            sl = slice(i, i + 64)
            mk = torch.zeros((xt[sl].shape[0], 96, 1), device=device)
            o = cw._forward_once(model, {
                'x_enc': xt[sl], 'x_mark_dec': mk, 'w_enc': wt[sl],
                'seq_w_nwp_hist': hnt[sl], 'seq_x_hist': xt[sl],
            })[:, :, -1]
            pr.append(o.cpu().numpy())
    p_norm = np.concatenate(pr, axis=0)
    sh = scaler[0]
    p_mw = np.clip(p_norm * sh.scale_[-1] + sh.mean_[-1], 0.0, None)
    raw = pd.DataFrame({'station': str(test_meta['station'].iloc[0]),
                        'valid_bjt': tmeta, 'pred': p_mw.reshape(-1)})
    m = test_meta.merge(raw, on=['station', 'valid_bjt'], validate='one_to_one')
    assert m['pred'].notna().all() and len(m) == len(test_meta)
    cap = m['cap_mw'].to_numpy('float64')
    p_clip = np.clip(m['pred'].to_numpy('float64'), 0.0, cap)
    nrmse = float(100.0 * np.sqrt(np.mean(((p_clip - m['y']) / cap) ** 2)))
    info = {
        'mode': mode, 'nrmse': nrmse, 'best_ep': int(best_ep),
        'epochs_run': int(epochs_run),
        'best_val_mse': round(float(best_val), 6),
        'sec': round(time.time() - t0, 2),
    }
    m_out = m[['station', 'valid_bjt', 'day', 'y', 'cap_mw']].copy()
    m_out['pred'] = p_clip
    return m_out, info


def _nrmse(g: pd.DataFrame, col: str) -> float:
    e = (g[col] - g['y']).to_numpy('float64')
    cap = g['cap_mw'].to_numpy('float64')
    return float(100.0 * np.sqrt(np.mean((e / cap) ** 2)))


def _summarize(out_dir: Path, abl_dir: Path) -> dict:
    meta = json.loads((abl_dir / 'fold_list.json').read_text(encoding='utf-8'))
    all_rows = []
    completed = []
    for item in meta:
        fp = out_dir / f"{item['fold']}.parquet"
        jp = out_dir / f"{item['fold']}.json"
        if fp.exists() and jp.exists():
            all_rows.append(pd.read_parquet(fp))
            completed.append(json.loads(jp.read_text(encoding='utf-8')))
    if not all_rows:
        return {}
    df = pd.concat(all_rows, ignore_index=True)
    summary = {
        'n_folds_done': len(completed),
        'folds_done': [c['fold'] for c in completed],
        'overall': {
            'full': round(_nrmse(df, 'full'), 4),
            'no_power': round(_nrmse(df, 'no_power'), 4),
            'no_hist_obs': round(_nrmse(df, 'no_hist_obs'), 4),
            'no_history_at_all': round(_nrmse(df, 'no_history_at_all'), 4),
            'lgbm_full': round(_nrmse(df, 'lgbm_full'), 4),
            'linear_sw_cosz': round(_nrmse(df, 'linear_sw_cosz'), 4),
        },
        'diff_vs_full_pp': {
            m: round(_nrmse(df, m) - _nrmse(df, 'full'), 4)
            for m in ('no_power', 'no_hist_obs', 'no_history_at_all')
        },
    }
    summary['per_fold'] = [
        {
            'fold': c['fold'],
            **{k: round(c['variants'][k]['nrmse'], 3) for k in
               ('full', 'no_power', 'no_hist_obs', 'no_history_at_all')},
            'lgbm_full': round(c['lgbm_full'], 3),
            'sw_cosz': round(c['linear_sw_cosz'], 3),
        }
        for c in completed
    ]
    (abl_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args()

    import torch
    from sklearn.preprocessing import StandardScaler

    device = torch.device('cuda' if args.device == 'cuda'
                         and torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(8)
    abl_dir = args.out_dir or ABL_DIR
    abl_dir.mkdir(parents=True, exist_ok=True)
    out_dir = abl_dir / 'parts'
    out_dir.mkdir(parents=True, exist_ok=True)

    fm = pd.read_csv(FOLD_CSV)
    main_df = pd.read_parquet(MAIN_PRED)
    df = pd.read_parquet(
        ROOT / 'projects/pv_pvod_day_ahead/data' / 'pvod_15min.parquet'
    )

    # Deterministic fold selection: all stations available + 2 extra.
    old_done = {p.stem for p in OLD_PARTS.glob('*.json')}
    selected = []
    for st_id, g in fm.groupby('station'):
        idxs = g.index.tolist()
        mid = idxs[len(idxs) // 2]
        # Prefer a mid fold that already has 'full' predictions; if the
        # station has none in old parts (station08/09), train 'full' too.
        pref = [i for i in idxs if fm.loc[i, 'fold'] in old_done]
        use_mid = pref[len(pref) // 2] if pref else mid
        selected.append(use_mid)
    for extra in (0, len(fm) - 1):
        if extra not in selected:
            selected.append(extra)
    selected = sorted(selected)
    meta_sel = [{'fold_index': int(i), 'fold': str(fm.loc[i, 'fold'])}
                for i in selected]
    (abl_dir / 'fold_list.json').write_text(
        json.dumps(meta_sel, indent=1) + '\n', encoding='utf-8')
    print(f'[ablation] selected {len(selected)} folds: '
          f'{[m["fold"] for m in meta_sel]} device={device}', flush=True)

    st_cache = {
        s: g.sort_values('valid_bjt').reset_index(drop=True)
        for s, g in df.groupby('station')
    }
    modes = ['no_power', 'no_hist_obs', 'no_history_at_all']
    t_all0 = time.time()

    for k, sel in enumerate(meta_sel):
        fi, fold_name = sel['fold_index'], sel['fold']
        out_pq = out_dir / f'{fold_name}.parquet'
        out_js = out_dir / f'{fold_name}.json'
        if out_pq.exists() and out_js.exists():
            print(f'[ablation] skip done {fold_name}', flush=True)
            continue
        frow = fm.iloc[fi]
        st = st_cache[str(frow['station'])]
        tmeta = main_df.loc[main_df['fold'] == fold_name, [
            'station', 'valid_bjt', 'day', 'y', 'cap_mw',
            'lgbm_full', 'linear_sw_cosz']].copy()
        lgb_n = _nrmse(tmeta, 'lgbm_full')
        sw_n = _nrmse(tmeta, 'linear_sw_cosz')
        cut = pd.Timestamp(frow['train_cut_bjt'])
        rows_pre = st.loc[st['valid_bjt'] < cut]
        sh = StandardScaler().fit(rows_pre[cw.HIS_COLS].to_numpy('float64'))
        sw = StandardScaler().fit(rows_pre[cw.NWP_COLS].to_numpy('float64'))
        scaler = (sh, sw)

        # Full reference: reuse exact saved predictions when available.
        base = tmeta.copy()
        variants = {'full': {'nrmse': lgb_n * 0.0, 'source': 'saved_part'}}
        old_pq = OLD_PARTS / f'{fold_name}.parquet'
        if old_pq.exists():
            old_df = pd.read_parquet(old_pq)[
                ['station', 'valid_bjt', 'cross_unet']
            ]
            base = base.merge(old_df, on=['station', 'valid_bjt'], how='left',
                              validate='one_to_one')
            assert base['cross_unet'].notna().all()
            base = base.rename(columns={'cross_unet': 'full'})
            variants['full'] = {'nrmse': _nrmse(base, 'full'), 'source': 'part'}
        else:
            win = _gap40_train(st, cut, scaler)
            m_full, inf_full = _train_variant(
                win, scaler, 'full', None, st, tmeta, device,
                args.max_epochs, args.patience)
            base['full'] = m_full['pred'].to_numpy('float64')
            variants['full'] = dict(inf_full, source='trained_now')
            variants['full']['nrmse'] = _nrmse(base, 'full')

        win = _gap40_train(st, cut, scaler)
        df_fold = base.copy()
        for mode in modes:
            m_out, info = _train_variant(
                win, scaler, mode, None, st, tmeta, device,
                args.max_epochs, args.patience)
            col = mode
            df_fold[col] = m_out['pred'].to_numpy('float64')
            variants[mode] = info
            print(
                f'[ablation] fold {k + 1}/{len(meta_sel)} {fold_name} '
                f'{mode}: nrmse={info["nrmse"]:.3f}% '
                f'(full={variants["full"]["nrmse"]:.3f}%, '
                f'lgbm={lgb_n:.3f}%) ep={info["best_ep"]}/{info["epochs_run"]} '
                f'sec={info["sec"]}', flush=True,
            )

        df_fold.to_parquet(out_pq, index=False)
        rec = {
            'fold': fold_name, 'lgbm_full': lgb_n, 'linear_sw_cosz': sw_n,
            'variants': variants,
        }
        out_js.write_text(json.dumps(rec, indent=1) + '\n', encoding='utf-8')
        s = _summarize(out_dir, abl_dir)
        print(
            f'[ablation] PROGRESS {len(s["folds_done"])}/{len(meta_sel)} '
            f'merged overall={s["overall"]} diff_pp={s["diff_vs_full_pp"]} '
            f'elapsed_min={(time.time() - t_all0) / 60:.1f}', flush=True,
        )


if __name__ == '__main__':
    main()
