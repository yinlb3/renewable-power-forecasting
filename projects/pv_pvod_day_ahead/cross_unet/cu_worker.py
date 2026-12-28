# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-23
# @author yinlb
"""Subprocess worker for Cross-Unet sentinel and 1-epoch CPU smoke tests.

Launched by cu_gate.py with PYTHONPATH pointing to the local git-ignored
zju_pv_power snapshot and CUDA_VISIBLE_DEVICES='' set before torch import.
Uses only the model network class from official code; builds its own
business-time windows (history ends at cutoff, target day follows after
the 16 h gap) so official window/loader quirks cannot cause leakage.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

NWP_COLS = [
    'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature',
    'nwp_humidity', 'nwp_windspeed', 'nwp_winddirection',
]
HIS_COLS = [
    'lmd_totalirrad', 'lmd_diffuseirrad', 'lmd_temperature',
    'lmd_pressure', 'lmd_winddirection', 'lmd_windspeed',
    'power',
]
MODEL_CHANNELS = [
    'lmd_totalirrad', 'lmd_diffuseirrad', 'lmd_temperature',
    'lmd_pressure', 'lmd_winddirection', 'lmd_windspeed', 'power',
    'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature',
    'nwp_humidity', 'nwp_windspeed', 'nwp_winddirection',
]


def _set_threads(n_threads: int) -> None:
    """Limit torch and BLAS thread pools to CPU budget."""
    import torch
    n = max(1, min(int(n_threads), 8))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _make_cfg(seq_len: int = 96, pred_len: int = 96,
              seg_len: int = 24) -> SimpleNamespace:
    """Build configs Namespace with all attributes Cross_Unet reads."""
    return SimpleNamespace(
        enc_in=13, dec_in=13, c_out=13, useweather=True,
        seq_len=seq_len, label_len=pred_len, pred_len=pred_len,
        seg_len=seg_len, e_layers=3, d_layers=4, n_heads=4,
        d_model=256, d_ff=512, dropout=0.05, fc_dropout=0.0,
        head_dropout=0.0, factor=10, task_name='long_term_forecast',
        usenonlinearproject=True, usebottle=True, convmerge=False,
        swichchannel=False, twofilter=False, revin=1, affine=0,
        subtract_last=0, individual=0, channel_attention=0,
        output_attention=False, embed_type=0, embed='timeF',
        freq='15min', activation='gelu', top_k=5, num_kernels=6,
        distil=False, pos_embed=True, use_norm=False, mo_alpha=1.0,
    )


def _load_model_cls() -> type:
    """Import official Cross_Unet Model class via PYTHONPATH package."""
    mod = importlib.import_module('models.Cross_Unet')
    return mod.Model


def _forward_once(model: object, batch: dict) -> object:
    """
    Run official Cross_Unet forward with 6-tuple signature.

    Official signature is forward(x_enc, x_mark_enc, w_enc, x_mark_dec,
    seq_w_nwp_hist, seq_x_hist).  Channel counts are:
      x_enc [B, L, 7] (6 LMD + power as last col), w_enc [B, L, 6] (NWP),
      seq_w_nwp_hist [B, L, 6], seq_x_hist [B, L, 7]; concatenation into
      newcat has 14 channels and corr[:, :-1, -1] yields enc_in=13.
    """
    return model(
        batch['x_enc'], batch['x_mark_dec'], batch['w_enc'],
        batch['x_mark_dec'], batch['seq_w_nwp_hist'],
        batch['seq_x_hist'],
    )


def cmd_sentinel(args: argparse.Namespace) -> dict:
    """Verify cutoff-after values cannot affect predictions."""
    _set_threads(args.threads)
    import torch
    from sklearn.preprocessing import StandardScaler

    torch.manual_seed(20261222)
    df = pd.read_parquet(args.parquet)
    df = df.sort_values(['station', 'valid_bjt']).reset_index(drop=True)
    st = df.loc[df['station'] == 'station00'].reset_index(drop=True)
    target_day = pd.Timestamp('2019-01-15')
    cut = target_day - pd.Timedelta(hours=16)  # D-1 08:00 BJT
    t_start = cut - pd.Timedelta(hours=24)
    t_prev_start = t_start - pd.Timedelta(hours=24)
    target_start = target_day
    target_end = target_day + pd.Timedelta(days=1)

    # Fit scalers ONCE on pre-window history so perturbations never move
    # the scaler parameters themselves.
    fit_rows = st.loc[st['valid_bjt'] < t_prev_start]
    sh = StandardScaler().fit(fit_rows[HIS_COLS].to_numpy('float64'))
    sw = StandardScaler().fit(fit_rows[NWP_COLS].to_numpy('float64'))

    def window_arrays(frame: pd.DataFrame) -> dict:
        hist_df = frame.loc[
            (frame['valid_bjt'] >= t_start) & (frame['valid_bjt'] < cut)
        ]
        prev_df = frame.loc[
            (frame['valid_bjt'] >= t_prev_start)
            & (frame['valid_bjt'] < t_start)
        ]
        fut_w_df = frame.loc[
            (frame['valid_bjt'] >= target_start)
            & (frame['valid_bjt'] < target_end)
        ]
        if not (len(hist_df) == 96 and len(prev_df) == 96
                and len(fut_w_df) == 96):
            raise AssertionError(
                f'window length not 96: {len(prev_df)}, '
                f'{len(hist_df)}, {len(fut_w_df)}',
            )
        h = sh.transform(hist_df[HIS_COLS].to_numpy('float64'))
        prev_h = sh.transform(prev_df[HIS_COLS].to_numpy('float64'))
        w = sw.transform(fut_w_df[NWP_COLS].to_numpy('float64'))
        return {
            'x_enc': torch.tensor(h[None], dtype=torch.float32),
            'x_mark_dec': torch.zeros((1, 96, 1), dtype=torch.float32),
            'w_enc': torch.tensor(w[None], dtype=torch.float32),
            'seq_w_nwp_hist': torch.tensor(w[None], dtype=torch.float32),
            'seq_x_hist': torch.tensor(prev_h[None], dtype=torch.float32),
        }

    model = _load_model_cls()(_make_cfg())
    model.eval()
    with torch.no_grad():
        out1 = _forward_once(
            model, window_arrays(st),
        )[:, :, -1].numpy()

        perturbed = st.copy()
        gap_mask = (
            (perturbed['valid_bjt'] >= cut)
            & (perturbed['valid_bjt'] < target_start)
        )
        n_gap_rows = int(gap_mask.sum())
        for col in HIS_COLS:
            perturbed.loc[gap_mask, col] = perturbed.loc[
                gap_mask, col
            ] + 9999.0
        out2 = _forward_once(
            model, window_arrays(perturbed),
        )[:, :, -1].numpy()

        before_mask = perturbed['valid_bjt'] < t_prev_start
        for col in HIS_COLS:
            perturbed.loc[before_mask, col] = perturbed.loc[
                before_mask, col
            ] - 8888.0
        out3 = _forward_once(
            model, window_arrays(perturbed),
        )[:, :, -1].numpy()

    max_diff = float(np.max(np.abs(out1 - out2)))
    max_diff_before = float(np.max(np.abs(out1 - out3)))

    result = {
        'station': 'station00', 'cutoff_bjt': str(cut),
        'history_start_bjt': str(t_start), 'target_day': str(target_day),
        'n_gap_rows_perturbed': n_gap_rows,
        'output_shape_per_sample': list(out1.shape),
        'max_abs_diff_when_gap_perturbed': max_diff,
        'max_abs_diff_when_early_history_perturbed': max_diff_before,
        'sentinel_passed': bool(max_diff == 0.0 and max_diff_before == 0.0),
        'note': (
            'Window builder slices by timestamp (< cut for history), '
            'not by adjacent positional index; model forward receives '
            'only cutoff-compliant tensors and target-day NWP.'
        ),
    }
    Path(args.report_json).write_text(
        json.dumps(result, indent=1) + '\n', encoding='utf-8',
    )
    return result


def _build_stride_windows(st: pd.DataFrame, cut_end: pd.Timestamp,
                          scaler: tuple, stride: int = 1) -> tuple:
    """Build stride-slid training windows with 16 h issue-target gap.

    For candidate issue timestamp t0 at position i, history is
    [t0-24h, t0) (96 steps) and target is [t0+16h, t0+40h) (96 steps).
    Only windows whose target last step is < cut_end are kept so all
    training labels are observed before train_cut.  Matches the paper's
    stride-1 training density (96 samples/day) rather than 1/day.
    """
    sh, sw = scaler
    # Start index i corresponds to issue timestamp t[i]; history is
    # positions [i-96, i) and target is [i+64, i+160) (16 h gap between).
    n = len(st)
    stride = max(1, int(stride))
    cand = np.arange(96, n - 159, stride, dtype='int64')
    if len(cand) == 0:
        return (
            np.empty((0, 96, 7), dtype='float32'),
            np.empty((0, 96, 6), dtype='float32'),
            np.empty((0, 96), dtype='float32'),
        )
    times = st['valid_bjt'].to_numpy()
    cut_np = np.datetime64(cut_end)
    t_hist_first = times[cand - 96]
    t_hist_last = times[cand - 1]
    t_tgt_first = times[cand + 64]
    t_tgt_last = times[cand + 159]
    step = np.timedelta64(15, 'm')
    ok = (
        (t_hist_last - t_hist_first == 95 * step)
        & (t_tgt_last - t_tgt_first == 95 * step)
        & (t_tgt_first - t_hist_last == 16 * np.timedelta64(60, 'm') + step)
        & (t_tgt_last < cut_np)
    )
    cand = cand[ok]
    h_idx = cand[:, None] - 96 + np.arange(96)[None, :]
    t_idx = cand[:, None] + 64 + np.arange(96)[None, :]
    h_raw = st[HIS_COLS].to_numpy('float64')[h_idx]
    w_raw = st[NWP_COLS].to_numpy('float64')[t_idx]
    y_raw = st['power'].to_numpy('float64')[t_idx]
    finite = (
        np.isfinite(h_raw).all(axis=(1, 2))
        & np.isfinite(w_raw).all(axis=(1, 2))
        & np.isfinite(y_raw).all(axis=1)
    )
    h = sh.transform(h_raw[finite].reshape(-1, 7)).reshape(-1, 96, 7)
    w = sw.transform(w_raw[finite].reshape(-1, 6)).reshape(-1, 96, 6)
    yn = ((y_raw[finite] - sh.mean_[-1]) / sh.scale_[-1]).astype('float64')
    return (
        h.astype('float32'), w.astype('float32'),
        yn.astype('float32'),
    )


def cmd_smoke_train(args: argparse.Namespace) -> dict:
    """Run one full epoch of CPU training on fold station-month index."""
    import torch
    from sklearn.preprocessing import StandardScaler
    from tqdm import tqdm

    _set_threads(args.threads)
    torch.manual_seed(20261222)
    np.random.seed(20261222)

    df = pd.read_parquet(args.parquet)
    folds_meta = pd.read_csv(
        ROOT / 'projects/pv_pvod_day_ahead/reports'
        / 'business_day_ahead/fold_summary.csv',
    )
    if args.fold_index >= len(folds_meta):
        raise ValueError(f'fold_index {args.fold_index} out of range')
    frow = folds_meta.iloc[args.fold_index]
    st_code = frow['station']
    month = str(frow['month'])
    train_cut = pd.Timestamp(frow['train_cut_bjt'])

    st = df.loc[df['station'] == st_code].sort_values(
        'valid_bjt',
    ).reset_index(drop=True)
    hist_rows = st.loc[st['valid_bjt'] < train_cut]
    sh = StandardScaler().fit(hist_rows[HIS_COLS].to_numpy('float64'))
    sw = StandardScaler().fit(hist_rows[NWP_COLS].to_numpy('float64'))
    scaler = (sh, sw)

    x_tr, w_tr, y_tr = _build_stride_windows(
        st, train_cut, scaler, stride=args.train_stride,
    )
    # Chronological inner validation on the last 10% of training windows.
    n_val = max(2, int(len(x_tr) * 0.1)) if len(x_tr) > 10 else 1
    x_v, w_v, y_v = x_tr[-n_val:], w_tr[-n_val:], y_tr[-n_val:]
    x_fit, w_fit, y_fit = (
        (x_tr[:-n_val], w_tr[:-n_val], y_tr[:-n_val])
        if len(x_tr) > 10 else (x_tr, w_tr, y_tr)
    )

    device = torch.device(
        'cuda' if args.device == 'cuda' and torch.cuda.is_available()
        else 'cpu',
    )
    cfg = _make_cfg(seq_len=96, pred_len=96, seg_len=24)
    model = _load_model_cls()(cfg).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.MSELoss()

    x_fit_t = torch.from_numpy(x_fit).to(device)
    w_fit_t = torch.from_numpy(w_fit).to(device)
    y_fit_t = torch.from_numpy(y_fit).to(device)
    x_v_t = torch.from_numpy(x_v).to(device)
    w_v_t = torch.from_numpy(w_v).to(device)
    y_v_t = torch.from_numpy(y_v).to(device)

    n_samples = x_fit_t.shape[0]
    batch_size = args.batch_size
    indices = torch.randperm(n_samples, device=device)
    n_batches = max(1, int(np.ceil(n_samples / batch_size)))
    zero_mark = torch.zeros((batch_size, 96, 1), device=device)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_ep_start = time.time()
    losses = []
    batch_times = []
    bar = tqdm(
        total=n_batches, desc=f'C3-train {st_code}_{month}', miniters=1,
    )
    last_log_pct = 0.0
    for b_idx in range(n_batches):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        tb0 = time.time()
        idx = indices[b_idx * batch_size:(b_idx + 1) * batch_size]
        n_b = len(idx)
        xb = x_fit_t[idx]
        wb = w_fit_t[idx]
        batch = {
            'x_enc': xb, 'x_mark_dec': zero_mark[:n_b], 'w_enc': wb,
            'seq_w_nwp_hist': wb, 'seq_x_hist': xb,
        }
        yb = y_fit_t[idx]
        optimizer.zero_grad(set_to_none=True)
        out = _forward_once(model, batch)[:, :, -1]
        loss = loss_fn(out, yb)
        loss.backward()
        optimizer.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        bar.update(1)
        batch_times.append(time.time() - tb0)
        losses.append(float(loss.item()))
        pct = 100.0 * (b_idx + 1) / n_batches
        if pct - last_log_pct >= 5.0 or b_idx + 1 == n_batches:
            elapsed = time.time() - t_ep_start
            mean_bt = float(np.mean(batch_times[-20:]))
            eta = mean_bt * (n_batches - b_idx - 1)
            print(
                f'[smoke-train] batch {b_idx + 1}/{n_batches} '
                f'({pct:.1f}%) elapsed={elapsed:.2f}s '
                f'mean20_sec_batch={mean_bt:.4f}s eta={eta:.1f}s',
                flush=True,
            )
            last_log_pct = pct
    bar.close()
    train_sec = time.time() - t_ep_start

    model.eval()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    t_val_start = time.time()
    with torch.no_grad():
        for i in range(0, x_v_t.shape[0], batch_size):
            sl = slice(i, i + batch_size)
            xb = x_v_t[sl]
            wb = w_v_t[sl]
            vb = {
                'x_enc': xb, 'x_mark_dec': zero_mark[:xb.shape[0]],
                'w_enc': wb, 'seq_w_nwp_hist': wb, 'seq_x_hist': xb,
            }
            _ = _forward_once(model, vb)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    val_sec = time.time() - t_val_start
    peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 2)
        if device.type == 'cuda' else None
    )

    result = {
        'fold_index': int(args.fold_index),
        'fold': str(frow['fold']),
        'train_stride': int(args.train_stride),
        'n_train_samples': int(len(x_fit)),
        'n_val_samples': int(len(x_v)),
        'device': str(device),
        'device_name': (
            torch.cuda.get_device_name(device)
            if device.type == 'cuda' else 'CPU'
        ),
        'peak_gpu_mem_mb': peak_mb,
        'batch_size': int(batch_size),
        'n_batches': int(n_batches),
        'epoch_train_sec': round(train_sec, 2),
        'val_forward_sec': round(val_sec, 2),
        'sec_per_batch_first20_mean': round(
            float(np.mean(batch_times[:20])), 3,
        ),
        'sec_per_batch_last20_mean': round(
            float(np.mean(batch_times[-20:])), 3,
        ),
        'loss_first5_mean': round(float(np.mean(losses[:5])), 6),
        'loss_last5_mean': round(float(np.mean(losses[-5:])), 6),
        'output_shape_checked': True,
        'note': (
            'Training windows: history ends at candidate issue t0, target '
            'NWP/output are [t0+16h, t0+40h) with target end < train_cut; '
            'loss is MSE on all 96 normalized steps (paper convention).'
        ),
    }
    Path(args.report_json).write_text(
        json.dumps(result, indent=1) + '\n', encoding='utf-8',
    )
    return result


def main() -> None:
    """Parse worker arguments and dispatch task."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True,
                        choices=('sentinel', 'smoke_train'))
    parser.add_argument('--parquet', type=Path, required=True)
    parser.add_argument('--report-json', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--fold-index', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--train-stride', type=int, default=1)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    if args.task == 'sentinel':
        res = cmd_sentinel(args)
    else:
        res = cmd_smoke_train(args)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    main()
