# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-23
# @author yinlb
"""Small controlled probe comparing Cross-Unet window conventions.

Runs a few folds under several training/test window phase conventions
with identical official hyperparameters, inner early stopping and cutoff
rules. Writes diagnostics to the case logs dir (never touches reports).
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import cu_worker as cw
import cu_full_train as cft

ROOT = Path(__file__).resolve().parents[3]


def _windows(st: pd.DataFrame, cut: pd.Timestamp, scaler: tuple,
             mode: str, is_test: bool, days: list | None = None) -> dict:
    sh, sw = scaler
    if is_test:
        xs, ns, ws, metas = [], [], [], []
        for day in days:
            d0 = pd.Timestamp(day)
            t0 = d0 - pd.Timedelta(hours=16)
            if mode in ('align48_stride1', 'align48_midnight'):
                h_grid = pd.date_range(
                    d0 - pd.Timedelta(hours=48), periods=96, freq='15min')
            else:
                h_grid = pd.date_range(
                    t0 - pd.Timedelta(hours=24), periods=96, freq='15min')
            t_grid = pd.date_range(d0, periods=96, freq='15min')
            assert h_grid[-1] < t0
            sub = st.loc[st['valid_bjt'] < t0].drop_duplicates('valid_bjt')
            sub = sub.set_index('valid_bjt')
            sub_w = st.drop_duplicates('valid_bjt').set_index('valid_bjt')
            hx = sub[cw.HIS_COLS].reindex(h_grid).ffill().fillna(
                pd.Series(sh.mean_, index=cw.HIS_COLS))
            hn = sub[cw.NWP_COLS].reindex(h_grid).ffill().fillna(
                pd.Series(sw.mean_, index=cw.NWP_COLS))
            w = sub_w[cw.NWP_COLS].reindex(t_grid)
            assert int(w.isna().sum().sum()) == 0, 'target NWP missing'
            w = w.ffill().fillna(pd.Series(sw.mean_, index=cw.NWP_COLS))
            xs.append(sh.transform(hx.to_numpy('float64')))
            ns.append(sw.transform(hn.to_numpy('float64')))
            ws.append(sw.transform(w.to_numpy('float64')))
            metas.extend(t_grid)
        return {
            'h': np.asarray(xs, dtype='float32'),
            'hn': np.asarray(ns, dtype='float32'),
            'w': np.asarray(ws, dtype='float32'),
            'meta': pd.to_datetime(metas),
        }

    # Training windows: always cutoff-compliant (target end < cut).
    st_i = st.drop_duplicates('valid_bjt').set_index('valid_bjt').sort_index()
    times = st['valid_bjt'].to_numpy()
    cut_np = np.datetime64(cut)
    step = np.timedelta64(15, 'm')
    n = len(st)
    if mode.endswith('midnight'):
        # Target start fixed at 00:00 BJT each training day (same phase
        # as test target day D 00:00). History follows same rule as test.
        days_all = np.unique(st['day'].to_numpy())
        rows_h, rows_n, rows_w, y_t, t0_list = [], [], [], [], []
        for dstr in days_all:
            d0 = pd.Timestamp(dstr)
            t_grid = pd.date_range(d0, periods=96, freq='15min')
            if t_grid[-1] >= cut:
                continue
            t0 = d0 - pd.Timedelta(hours=16)
            if mode.startswith('align48'):
                h_grid = pd.date_range(
                    d0 - pd.Timedelta(hours=48), periods=96, freq='15min')
            else:
                h_grid = pd.date_range(
                    t0 - pd.Timedelta(hours=24), periods=96, freq='15min')
            hx = st_i[cw.HIS_COLS].reindex(h_grid)
            hn = st_i[cw.NWP_COLS].reindex(h_grid)
            w = st_i[cw.NWP_COLS].reindex(t_grid)
            y = st_i['power'].reindex(t_grid)
            if (hx.isna().any().any() or hn.isna().any().any()
                    or w.isna().any().any() or y.isna().any()):
                continue
            rows_h.append(sh.transform(hx.to_numpy('float64')))
            rows_n.append(sw.transform(hn.to_numpy('float64')))
            rows_w.append(sw.transform(w.to_numpy('float64')))
            y_t.append(((y.to_numpy('float64') - sh.mean_[-1])
                        / sh.scale_[-1]))
            t0_list.append((t_grid[0], t_grid[-1]))
        h = np.asarray(rows_h, dtype='float32')
        hn = np.asarray(rows_n, dtype='float32')
        w = np.asarray(rows_w, dtype='float32')
        y_arr = np.asarray(y_t, dtype='float32')
        tgt_first = np.array([t[0] for t in t0_list], dtype='datetime64[ns]')
        tgt_last = np.array([t[1] for t in t0_list], dtype='datetime64[ns]')
    else:
        # 40h start offset: history [s, s+96), target [s+160, s+256).
        cand = np.arange(0, n - 255, 1, dtype='int64')
        ok = (
            (times[cand + 95] - times[cand] == 95 * step)
            & (times[cand + 255] - times[cand + 160] == 95 * step)
            & (times[cand + 160] - times[cand] == 160 * step)
            & (times[cand + 255] < cut_np)
        )
        cand = cand[ok]
        h_idx = cand[:, None] + np.arange(96)[None, :]
        t_idx = cand[:, None] + 160 + np.arange(96)[None, :]
        h = sh.transform(st[cw.HIS_COLS].to_numpy('float64')[h_idx].reshape(
            -1, 7)).reshape(-1, 96, 7).astype('float32')
        hn = sw.transform(st[cw.NWP_COLS].to_numpy('float64')[h_idx].reshape(
            -1, 6)).reshape(-1, 96, 6).astype('float32')
        w = sw.transform(st[cw.NWP_COLS].to_numpy('float64')[t_idx].reshape(
            -1, 6)).reshape(-1, 96, 6).astype('float32')
        y_arr = ((st['power'].to_numpy('float64')[t_idx] - sh.mean_[-1])
                 / sh.scale_[-1]).astype('float32')
        tgt_first = times[cand + 160]
        tgt_last = times[cand + 255]

    if len(h) < 10:
        return {
            'h': h, 'hn': hn, 'w': w, 'y': y_arr,
            'fit': np.ones(len(h), dtype=bool),
            'val': np.zeros(len(h), dtype=bool),
        }
    order = np.argsort(tgt_first)
    split_pos = max(1, int(len(order) * 0.9))
    split_t = tgt_first[order[split_pos - 1]]
    fit_mask = tgt_last < split_t
    val_mask = (tgt_first >= split_t) & (tgt_last < cut_np)
    if fit_mask.sum() < 5 or val_mask.sum() < 1:
        fit_mask = np.ones(len(h), dtype=bool)
        val_mask = np.zeros(len(h), dtype=bool)
    return {
        'h': h, 'hn': hn, 'w': w, 'y': y_arr, 'fit': fit_mask, 'val': val_mask,
    }


def _run_one(st: pd.DataFrame, frow: pd.Series, days: list,
             test_meta: pd.DataFrame, mode: str, device: object,
             max_epochs: int, patience: int) -> dict:
    import torch
    cut = pd.Timestamp(frow['train_cut_bjt'])
    scaler = cft._scaler_fit(st, cut)
    win = _windows(st, cut, scaler, mode, False)
    tw = _windows(st, cut, scaler, mode, True, days)
    torch.manual_seed(20261222)
    np.random.seed(20261222)
    cfg = cw._make_cfg(seq_len=96, pred_len=96, seg_len=24)
    model = cw._load_model_cls()(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.MSELoss()
    bs = 128
    h_a = torch.from_numpy(win['h']).to(device)
    hn_a = torch.from_numpy(win['hn']).to(device)
    w_a = torch.from_numpy(win['w']).to(device)
    y_a = torch.from_numpy(win['y']).to(device)
    fit_idx = np.flatnonzero(win['fit'])
    val_idx = np.flatnonzero(win['val'])
    best_val, best_state, best_ep, bad = float('inf'), None, 0, 0
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = fit_idx[np.random.permutation(len(fit_idx))]
        for b0 in range(0, len(perm), bs):
            bi = torch.from_numpy(perm[b0:b0 + bs]).to(device)
            opt.zero_grad(set_to_none=True)
            mk = cft._torch_zeros(len(bi), device)
            out = cw._forward_once(model, {
                'x_enc': h_a[bi], 'x_mark_dec': mk,
                'w_enc': w_a[bi], 'seq_w_nwp_hist': hn_a[bi],
                'seq_x_hist': h_a[bi],
            })[:, :, -1]
            loss = loss_fn(out, y_a[bi])
            loss.backward()
            opt.step()
        if len(val_idx) > 0:
            model.eval()
            vls = []
            with torch.no_grad():
                for v0 in range(0, len(val_idx), 256):
                    vi = torch.from_numpy(val_idx[v0:v0 + 256]).to(device)
                    o = cw._forward_once(model, {
                        'x_enc': h_a[vi],
                        'x_mark_dec': cft._torch_zeros(len(vi), device),
                        'w_enc': w_a[vi], 'seq_w_nwp_hist': hn_a[vi],
                        'seq_x_hist': h_a[vi],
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
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    del h_a, hn_a, w_a, y_a
    xt = torch.from_numpy(tw['h']).to(device)
    hnt = torch.from_numpy(tw['hn']).to(device)
    wt = torch.from_numpy(tw['w']).to(device)
    pr = []
    with torch.no_grad():
        for i in range(0, xt.shape[0], 32):
            sl = slice(i, i + 32)
            o = cw._forward_once(model, {
                'x_enc': xt[sl],
                'x_mark_dec': cft._torch_zeros(len(xt[sl]), device),
                'w_enc': wt[sl], 'seq_w_nwp_hist': hnt[sl],
                'seq_x_hist': xt[sl],
            })[:, :, -1]
            pr.append(o.cpu().numpy())
    p_norm = np.concatenate(pr, axis=0)
    sh = scaler[0]
    p_mw = np.clip(p_norm * sh.scale_[-1] + sh.mean_[-1], 0.0, None)
    df_p = pd.DataFrame({
        'station': str(frow['station']),
        'valid_bjt': tw['meta'],
        'p': p_mw.reshape(-1),
    })
    m = test_meta.merge(df_p, on=['station', 'valid_bjt'], how='left')
    assert m['p'].notna().all()
    cap = m['cap_mw'].to_numpy('float64')
    nrmse = float(100 * np.sqrt(np.mean(
        ((np.clip(m['p'], 0, cap) - m['y']) / cap) ** 2)))
    return {
        'fold': str(frow['fold']), 'mode': mode, 'nrmse': round(nrmse, 3),
        'n_fit': int(len(fit_idx)), 'n_val': int(len(val_idx)),
        'best_ep': best_ep, 'ep_run': ep, 'val_mse': round(best_val, 5),
        'sec': round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    args = parser.parse_args()
    import torch
    use_cuda = args.device == 'cuda' and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    torch.set_num_threads(8)
    df = pd.read_parquet(
        ROOT / 'projects/pv_pvod_day_ahead/data' / 'pvod_15min.parquet'
    )
    main_df = pd.read_parquet(cft.MAIN_PRED)
    fm = pd.read_csv(cft.FOLD_CSV)
    fold_indices = [0, 10, 20, 35, 40, 55]
    modes = [
        'gap40_stride1', 'gap40_midnight',
        'align48_stride1', 'align48_midnight',
    ]
    out_rows = []
    out_path = (
        ROOT / 'projects/pv_pvod_day_ahead/logs/cu_gate'
        / 'win_probe_results_v2.json'
    )
    for fi in fold_indices:
        frow = fm.iloc[fi]
        st = df[df['station'] == frow['station']].sort_values(
            'valid_bjt').reset_index(drop=True)
        tmeta = main_df[main_df['fold'] == frow['fold']][
            ['station', 'valid_bjt', 'y', 'cap_mw']].copy()
        days = sorted(main_df.loc[main_df['fold'] == frow['fold'], 'day']
                      .unique().tolist())
        g = main_df[main_df['fold'] == frow['fold']]
        lgb_nrmse = float(100 * np.sqrt(np.mean(
            ((g['lgbm_full'] - g['y']) / g['cap_mw']) ** 2)))
        sw_nrmse = float(100 * np.sqrt(np.mean(
            ((g['linear_sw_cosz'] - g['y']) / g['cap_mw']) ** 2)))
        print(f'=== fold {fi} {frow["fold"]} lgbm={lgb_nrmse:.2f}% '
              f'sw_cosz={sw_nrmse:.2f}% ===', flush=True)
        for mode in modes:
            r = _run_one(st, frow, days, tmeta, mode, device,
                         args.max_epochs, args.patience)
            r['lgbm_nrmse'] = round(lgb_nrmse, 3)
            r['sw_cosz_nrmse'] = round(sw_nrmse, 3)
            out_rows.append(r)
            out_path.write_text(
                json.dumps(out_rows, indent=1) + '\n', encoding='utf-8')
            print(f'  {mode:20s} nrmse={r["nrmse"]:.3f}% '
                  f'nfit={r["n_fit"]} ep={r["best_ep"]}/{r["ep_run"]} '
                  f'val={r["val_mse"]:.4f} sec={r["sec"]}', flush=True)


if __name__ == '__main__':
    main()
