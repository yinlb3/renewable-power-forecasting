# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-23
# @author yinlb
"""Cross-Unet full-budget business-day-ahead training on GPU (87 folds).

Uses official model class, official hyper-parameters and full budget
(100 epochs max, patience 10, lr 1e-4, batch size 128, seg_len 24,
d_model 256, d_ff 512, e_layers 3, d_layers 4, n_heads 4, dropout 0.05).
Only the business window timing is adapted: history ends at cutoff t0
(D-1 08:00 BJT) and target window is [t0+16h, t0+40h) = day D 00:00-24:00.
Early stopping uses an inner chronological validation split whose label
intervals never overlap training labels; test days are never used for
early stopping or tuning. Per-fold checkpoints allow resume.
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
MAIN_PRED = (
    ROOT / 'projects/pv_pvod_day_ahead/data'
    / 'pvod_forecast_predictions_business_day_ahead.parquet'
)
FOLD_CSV = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'business_day_ahead/fold_summary.csv'
)
PARTS_DIR = ROOT / 'projects/pv_pvod_day_ahead/logs/cu_full_parts'
DEFAULT_OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'cross_unet_business_day_ahead'
)

HYPERPARAMS = {
    'max_epochs': 100,
    'patience': 10,
    'lr': 1e-4,
    'batch_size': 128,
    'd_model': 256,
    'd_ff': 512,
    'e_layers': 3,
    'd_layers': 4,
    'n_heads': 4,
    'factor': 10,
    'seg_len': 24,
    'seq_len': 96,
    'pred_len': 96,
    'dropout': 0.05,
    'fc_dropout': 0.0,
    'head_dropout': 0.0,
    'enc_in': 13,
    'train_stride': 1,
    'seed': 20261222,
}


def _scaler_fit(st: pd.DataFrame, train_cut: pd.Timestamp) -> tuple:
    """Fit StandardScaler on pre-cutoff rows only."""
    from sklearn.preprocessing import StandardScaler
    rows = st.loc[st['valid_bjt'] < train_cut]
    sh = StandardScaler().fit(rows[cw.HIS_COLS].to_numpy('float64'))
    sw = StandardScaler().fit(rows[cw.NWP_COLS].to_numpy('float64'))
    return sh, sw


def _train_windows(st: pd.DataFrame, train_cut: pd.Timestamp,
                   scaler: tuple, stride: int = 1) -> dict:
    """Build cutoff-safe windows plus inner fit/val split masks."""
    sh, sw = scaler
    n = len(st)
    cand = np.arange(96, n - 159, max(1, int(stride)), dtype='int64')
    times = st['valid_bjt'].to_numpy()
    cut_np = np.datetime64(train_cut)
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
    split_pos = (
        max(1, int(len(order) * 0.9)) if len(order) >= 20 else len(order)
    )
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


def _test_day_windows(st: pd.DataFrame, days: list, scaler: tuple) -> dict:
    """Build business-day test windows aligned to exact BJT time grids."""
    sh, sw = scaler
    st_pre = st.drop_duplicates('valid_bjt', keep='last').set_index('valid_bjt')
    xs, ns, ws, metas = [], [], [], []
    n_fill_x, n_fill_w, n_windows = 0, 0, 0
    for day in days:
        d0 = pd.Timestamp(day)
        t0 = d0 - pd.Timedelta(hours=16)
        h_grid = pd.date_range(
            t0 - pd.Timedelta(hours=24), periods=96, freq='15min',
        )
        t_grid = pd.date_range(d0, periods=96, freq='15min')
        assert h_grid[-1] < t0 and t_grid[0] == t0 + pd.Timedelta(hours=16)
        sub_h = st_pre.loc[st_pre.index < t0]
        hx = sub_h[cw.HIS_COLS].reindex(h_grid)
        hn = sub_h[cw.NWP_COLS].reindex(h_grid)
        miss_x = int(hx.isna().sum().sum() + hn.isna().sum().sum())
        hx = hx.ffill().fillna(pd.Series(sh.mean_, index=cw.HIS_COLS))
        hn = hn.ffill().fillna(pd.Series(sw.mean_, index=cw.NWP_COLS))
        w = st_pre[cw.NWP_COLS].reindex(t_grid)
        miss_w = int(w.isna().sum().sum())
        w = w.ffill().fillna(pd.Series(sw.mean_, index=cw.NWP_COLS))
        xs.append(sh.transform(hx.to_numpy('float64')))
        ns.append(sw.transform(hn.to_numpy('float64')))
        ws.append(sw.transform(w.to_numpy('float64')))
        metas.extend((str(day)[:10], t) for t in t_grid)
        n_fill_x += miss_x
        n_fill_w += miss_w
        n_windows += 1
    return {
        'x': np.asarray(xs, dtype='float32'),
        'hn': np.asarray(ns, dtype='float32'),
        'w': np.asarray(ws, dtype='float32'),
        'meta': metas,
        'n_windows': n_windows,
        'n_hist_slots_filled': n_fill_x,
        'n_nwp_slots_filled': n_fill_w,
    }


def _batch_loss(model: object, h: object, hn: object, w: object,
                y: object, loss_fn: object) -> object:
    """Forward and normalized 96-step MSE loss."""
    batch = {
        'x_enc': h, 'x_mark_dec': _torch_zeros(len(h), h.device),
        'w_enc': w, 'seq_w_nwp_hist': hn, 'seq_x_hist': h,
    }
    out = cw._forward_once(model, batch)[:, :, -1]
    return loss_fn(out, y)


def _torch_zeros(n: int, device: object) -> object:
    """Create zero time-mark tensor [B, 96, 1] on device."""
    import torch
    return torch.zeros((n, 96, 1), dtype=torch.float32, device=device)


def _train_fold(frow: pd.Series, st: pd.DataFrame, days: list,
                test_meta: pd.DataFrame, device: object) -> tuple:
    """Train one fold with official budget and inner early stopping."""
    import torch
    sh_scaler = _scaler_fit(st, pd.Timestamp(frow['train_cut_bjt']))
    train_cut = pd.Timestamp(frow['train_cut_bjt'])
    win = _train_windows(st, train_cut, sh_scaler, stride=1)
    cfg = cw._make_cfg(seq_len=96, pred_len=96, seg_len=24)
    seed = int(HYPERPARAMS['seed'])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = cw._load_model_cls()(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=HYPERPARAMS['lr'])
    loss_fn = torch.nn.MSELoss()
    bs = int(HYPERPARAMS['batch_size'])
    patience = int(HYPERPARAMS['patience'])

    h_all = torch.from_numpy(win['h']).to(device)
    hn_all = torch.from_numpy(win['hn']).to(device)
    w_all = torch.from_numpy(win['w']).to(device)
    y_all = torch.from_numpy(win['y']).to(device)
    fit_idx = np.flatnonzero(win['fit'])
    val_idx = np.flatnonzero(win['val'])

    best_val = float('inf')
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    epochs_run = 0
    t_fold0 = time.time()
    for epoch in range(1, int(HYPERPARAMS['max_epochs']) + 1):
        model.train()
        perm = fit_idx[np.random.permutation(len(fit_idx))]
        losses = []
        for b0 in range(0, len(perm), bs):
            bidx = torch.from_numpy(perm[b0:b0 + bs]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _batch_loss(
                model, h_all[bidx], hn_all[bidx],
                w_all[bidx], y_all[bidx], loss_fn,
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        epochs_run = epoch
        if len(val_idx) > 0:
            model.eval()
            vloss = []
            with torch.no_grad():
                for v0 in range(0, len(val_idx), bs * 2):
                    vidx = torch.from_numpy(
                        val_idx[v0:v0 + bs * 2]).to(device)
                    out_loss = _batch_loss(
                        model, h_all[vidx], hn_all[vidx],
                        w_all[vidx], y_all[vidx], loss_fn,
                    )
                    vloss.append(float(out_loss.item()) * len(vidx))
            val_loss = sum(vloss) / max(1, len(val_idx))
        else:
            val_loss = float(np.mean(losses))
        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 5 == 0 or bad_epochs == patience:
            el = time.time() - t_fold0
            print(
                f'[{frow["fold"]}] epoch {epoch}/{HYPERPARAMS["max_epochs"]} '
                f'train_mse={np.mean(losses):.5f} val_mse={val_loss:.5f} '
                f'best_ep={best_epoch} bad={bad_epochs}/{patience} '
                f'elapsed={el:.1f}s',
                flush=True,
            )
        if bad_epochs >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    del h_all, hn_all, w_all, y_all
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    tw = _test_day_windows(st, days, sh_scaler)
    xt = torch.from_numpy(tw['x']).to(device)
    hnt = torch.from_numpy(tw['hn']).to(device)
    wt = torch.from_numpy(tw['w']).to(device)
    preds = []
    with torch.no_grad():
        for i in range(0, xt.shape[0], 64):
            out = cw._forward_once(model, {
                'x_enc': xt[i:i + 64],
                'x_mark_dec': _torch_zeros(len(xt[i:i + 64]), device),
                'w_enc': wt[i:i + 64],
                'seq_w_nwp_hist': hnt[i:i + 64],
                'seq_x_hist': xt[i:i + 64],
            })[:, :, -1]
            preds.append(out.detach().cpu().numpy())
    p_norm = np.concatenate(preds, axis=0)
    sh = sh_scaler[0]
    p_mw = np.clip(p_norm * sh.scale_[-1] + sh.mean_[-1], 0.0, None)
    raw_pred = pd.DataFrame({
        'station': str(frow['station']),
        'valid_bjt': pd.to_datetime([m[1] for m in tw['meta']]),
        'cross_unet_raw': p_mw.reshape(-1),
    })
    merged = test_meta.merge(
        raw_pred, on=['station', 'valid_bjt'], how='left',
        validate='one_to_one',
    )
    assert len(merged) == len(test_meta)
    assert merged['cross_unet_raw'].notna().all()
    cap = merged['cap_mw'].to_numpy('float64')
    merged['cross_unet'] = np.clip(
        merged['cross_unet_raw'].to_numpy('float64'), 0.0, cap,
    )
    out_df = merged[[
        'station', 'valid_bjt', 'day', 'month', 'fold', 'y', 'cap_mw',
        'cross_unet',
    ]].copy()
    info = {
        'fold': str(frow['fold']),
        'station': str(frow['station']),
        'month': str(frow['month']),
        'train_cut_bjt': str(train_cut),
        'n_fit_windows': int(len(fit_idx)),
        'n_val_windows': int(len(val_idx)),
        'best_epoch': int(best_epoch),
        'epochs_run': int(epochs_run),
        'best_val_mse_norm': round(float(best_val), 6),
        'fold_elapsed_sec': round(time.time() - t_fold0, 2),
        'n_test_windows_96step': int(tw['n_windows']),
        'n_test_rows_matched': int(len(out_df)),
        'n_hist_slots_filled_in_test': int(tw['n_hist_slots_filled']),
        'n_nwp_slots_filled_in_test': int(tw['n_nwp_slots_filled']),
        'fold_nrmse_cap_pct': float(
            100.0 * np.sqrt(np.mean(
                ((out_df['cross_unet'] - out_df['y']) / cap) ** 2,
            )),
        ),
    }
    return out_df, info


def _aggregate(out_dir: Path) -> dict:
    """Aggregate per-fold parts, compute metrics and bootstrap CIs."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'pvod_forecast', ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py',
    )
    pvc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pvc)

    main_df = pd.read_parquet(MAIN_PRED)
    parts = []
    infos = []
    for fold_name in sorted(main_df['fold'].unique()):
        pq = PARTS_DIR / f'{fold_name}.parquet'
        js = PARTS_DIR / f'{fold_name}.json'
        assert pq.exists() and js.exists(), f'missing part {fold_name}'
        parts.append(pd.read_parquet(pq))
        infos.append(json.loads(js.read_text(encoding='utf-8')))
    pred = pd.concat(parts, ignore_index=True)
    keep_cols = ['station', 'valid_bjt', 'y', 'cap_mw', 'day', 'month',
                 'fold'] + list(pvc.VALID_MODELS)
    m = main_df[keep_cols].merge(
        pred[['station', 'valid_bjt', 'cross_unet']],
        on=['station', 'valid_bjt'], how='inner', validate='one_to_one',
    )
    assert len(m) == 105083, f'row count {len(m)} != 105083'
    assert m['fold'].nunique() == 87
    assert m['cross_unet'].notna().all()
    out_dir.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out_dir / 'predictions.parquet', index=False)

    old_models = list(pvc.MODELS)
    pvc.MODELS = ['cross_unet']
    overall = pd.DataFrame([
        {'model': 'cross_unet', **pvc._basic_metrics(m, 'cross_unet')},
    ])
    pvc.MODELS = ['cross_unet']
    rows_by = {}
    for key in ('station', 'month', 'fold'):
        recs = []
        for k, g in m.groupby(key, sort=True):
            r = {'model': 'cross_unet', key: k}
            r.update(pvc._basic_metrics(g, 'cross_unet'))
            recs.append(r)
        rows_by[key] = pd.DataFrame(recs)

    m_boot = m[['day', 'y', 'cap_mw', 'cross_unet',
                'lgbm_full', 'linear_sw_cosz']].copy()
    pvc.MODELS = ['cross_unet', 'lgbm_full', 'linear_sw_cosz']
    ci_df, ct_df = pvc._bootstrap(
        m_boot, n_boot=2000, seed=20261222,
        bases=['lgbm_full', 'linear_sw_cosz'],
    )
    ci_cu = ci_df.loc[ci_df['model'] == 'cross_unet'].iloc[0]
    pvc.MODELS = old_models

    overall.to_csv(out_dir / 'metrics_overall.csv', index=False)
    rows_by['station'].to_csv(
        out_dir / 'metrics_by_station.csv', index=False)
    rows_by['month'].to_csv(out_dir / 'metrics_by_month.csv', index=False)
    rows_by['fold'].to_csv(out_dir / 'metrics_by_fold.csv', index=False)
    ci_df.to_csv(out_dir / 'bootstrap_nrmse.csv', index=False)
    ct_keep = ct_df.loc[ct_df['contrast'].str.startswith('cross_unet')]
    ct_keep.to_csv(out_dir / 'bootstrap_contrast.csv', index=False)

    y = m['y'].to_numpy('float64')
    cap = m['cap_mw'].to_numpy('float64')
    indep = float(100.0 * np.sqrt(
        np.mean(((y - m['cross_unet'].to_numpy('float64')) / cap) ** 2)))
    assert abs(indep - float(overall['nrmse_cap_pct'].iloc[0])) < 1e-9

    summary = {
        'model': 'cross_unet',
        'role': 'field_method_with_history_inputs',
        'note': (
            'Uses historical power + LMD + NWP inputs in addition to '
            'target-day NWP; report in a separate supplementary table, '
            'do not mix into the NWP-only primary ranking.'
        ),
        'protocol': 'business_day_ahead',
        'n': int(len(m)),
        'n_folds': int(m['fold'].nunique()),
        'n_days': int(m['day'].nunique()),
        'nrmse_cap_pct': indep,
        'ci95_low': float(ci_cu['ci_low']),
        'ci95_high': float(ci_cu['ci_high']),
        'rmse_mw': float(overall['rmse_mw'].iloc[0]),
        'mae_mw': float(overall['mae_mw'].iloc[0]),
        'bias_mw': float(overall['bias_mw'].iloc[0]),
        'r2': float(overall['r2'].iloc[0]),
        'budget': HYPERPARAMS,
        'budget_discount_applied': False,
        'early_stopping': 'inner chronological val split, labels disjoint',
        'business_window': (
            'history [D-1 08:00, D-1 08:00 + 24h) ending at cutoff t0, '
            'target [t0+16h, t0+40h) = day D 00:00-24:00 BJT'
        ),
        'input_adaptation': (
            'seq_w_nwp_hist = history NWP (6ch), seq_x_hist = history '
            'x_enc (7ch) so corr channels align with cat(w_enc, x_enc)'
        ),
        'test_slot_filling': {
            'total_hist_slots_filled': sum(
                i['n_hist_slots_filled_in_test'] for i in infos),
            'total_nwp_slots_filled': sum(
                i['n_nwp_slots_filled_in_test'] for i in infos),
            'total_test_windows': sum(
                i['n_test_windows_96step'] for i in infos),
            'method': 'ffill within pre-cutoff history / past NWP, '
                      'then train-scaler mean',
        },
        'timing_sec': {
            'sum_fold_train_and_eval': round(
                sum(i['fold_elapsed_sec'] for i in infos), 1),
            'mean_fold_sec': round(
                float(np.mean([i['fold_elapsed_sec'] for i in infos])), 2),
            'mean_epochs_run': round(
                float(np.mean([i['epochs_run'] for i in infos])), 2),
            'mean_best_epoch': round(
                float(np.mean([i['best_epoch'] for i in infos])), 2),
        },
        'contrasts': ct_keep.to_dict('records'),
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    return summary


def main() -> None:
    """Run full 87-fold training with per-fold resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--parquet', type=Path,
        default=(
            ROOT / 'projects/pv_pvod_day_ahead/data' / 'pvod_15min.parquet'
        ),
    )
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--only-fold', type=int, default=-1,
                        help='if >=0, run only this fold index and exit')
    args = parser.parse_args()

    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu_name = (
        torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    )
    print(f'[cu_full] device={device} name={gpu_name} threads_cpu='
          f'{torch.get_num_threads()}', flush=True)
    torch.set_num_threads(min(8, _os_cpu()))

    df = pd.read_parquet(args.parquet)
    main_df = pd.read_parquet(MAIN_PRED)
    folds_meta = pd.read_csv(FOLD_CSV)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    st_map = {
        st_id: g.sort_values('valid_bjt').reset_index(drop=True)
        for st_id, g in df.groupby('station')
    }
    test_meta_map = {
        f: g[['station', 'valid_bjt', 'day', 'month', 'fold', 'y', 'cap_mw']]
        .copy()
        for f, g in main_df.groupby('fold')
    }

    if args.only_fold >= 0:
        todo_indices = [int(args.only_fold)]
    else:
        todo_indices = list(range(len(folds_meta)))

    t_all0 = time.time()
    pending = [
        i for i in todo_indices
        if not (PARTS_DIR / f'{folds_meta.iloc[i]["fold"]}.parquet').exists()
        or not (PARTS_DIR / f'{folds_meta.iloc[i]["fold"]}.json').exists()
    ]
    print(f'[cu_full] total target folds={len(todo_indices)}, '
          f'already done={len(todo_indices) - len(pending)}, '
          f'to run={len(pending)}', flush=True)
    for k, fi in enumerate(pending):
        frow = folds_meta.iloc[fi]
        fold_name = str(frow['fold'])
        t_meta = test_meta_map[fold_name]
        days = sorted(t_meta['day'].unique().tolist())
        t0 = time.time()
        out_df, info = _train_fold(
            frow, st_map[str(frow['station'])], days, t_meta, device,
        )
        out_df.to_parquet(PARTS_DIR / f'{fold_name}.parquet', index=False)
        (PARTS_DIR / f'{fold_name}.json').write_text(
            json.dumps(info, indent=2) + '\n', encoding='utf-8',
        )
        print(
            f'[cu_full] DONE {k + 1}/{len(pending)} {fold_name} '
            f'nrmse={info["fold_nrmse_cap_pct"]:.3f}% '
            f'best_ep={info["best_epoch"]} ep_run={info["epochs_run"]} '
            f'fold_sec={time.time() - t0:.1f} '
            f'total_elapsed_min={(time.time() - t_all0) / 60.0:.1f}',
            flush=True,
        )

    if args.only_fold >= 0:
        return
    summary = _aggregate(args.out_dir)
    summary['gpu_name'] = gpu_name
    summary['wall_clock_sec_total_session'] = round(time.time() - t_all0, 1)
    (args.out_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    print('[cu_full] ALL DONE summary:', json.dumps(
        {k: summary[k] for k in ('nrmse_cap_pct', 'ci95_low', 'ci95_high')},
    ), flush=True)


def _os_cpu() -> int:
    """Return logical CPU count."""
    import os
    return os.cpu_count() or 8


if __name__ == '__main__':
    main()
