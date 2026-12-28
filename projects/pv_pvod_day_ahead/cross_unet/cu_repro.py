# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-24
# @author yinlb
"""Official-native Cross-Unet reproduction + history ablation on paper data.

Runs the UNMODIFIED official Exp_Main.train loop (official Dataset_Custom,
lradj='type3' decay schedule via adjust_learning_rate, official EarlyStopping,
seed 2021, 80/10/10 chronological split) on the official S-1..S-4 CSV files
from full_dataset.zip (extracted to a fresh local folder). Test inference
mirrors official Exp_Main.test metrics without PNG plotting.

Modes (model class unchanged, input tensors masked identically in train/val/
test via a wrapper module around official Model; x_enc has 7 history columns
and w_enc has 6 future NWP columns, concatenated inside Model to 13 channels):
  full            - unmasked official inputs
  no_power        - history power col zeroed in x_enc / seq_x_hist
  no_hist_obs     - all 7 history observation cols zeroed in x_enc / seq_x_hist
  no_history_all  - no_hist_obs plus seq_w_nwp_hist also zeroed

Outputs go to --out-dir (default git-ignored logs/cu_official_repro/).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
ZJU_ROOT = ROOT / 'projects/pv_pvod_day_ahead/local_src/zju_pv_power'
OUT_DIR = ROOT / 'projects/pv_pvod_day_ahead/logs/cu_official_repro'
MODES = ('full', 'no_power', 'no_hist_obs', 'no_history_all', 'static_corr',
         'permute_corr')


def _extract_csv(csv_dir: Path) -> None:
    """Extract S-1..S-4 CSVs from official zip into a fresh local folder."""
    csv_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZJU_ROOT / 'full_dataset.zip') as zf:
        for name in ('S-1.csv', 'S-2.csv', 'S-3.csv', 'S-4.csv'):
            member = next(
                n for n in zf.namelist() if n.endswith('/' + name)
            )
            dest = csv_dir / name
            if not dest.exists():
                dest.write_bytes(zf.read(member))


def _build_args(root_path: str, station_name: str, setting_tag: str,
                checkpoints_dir: Path) -> SimpleNamespace:
    """Mirror use_cross_unet.py args for pred_len=96 ordinary PVOD NWP."""
    return SimpleNamespace(
        random_seed=2021,
        model_id='repro96_' + station_name + '_' + setting_tag,
        model='Cross_Unet', data='custom',
        root_path=root_path, features='S', target='OT', freq='15min',
        checkpoints=str(checkpoints_dir) + '/',
        scaling=True, groupid=station_name, station_name=station_name,
        deployment=False, seq_len=96, label_len=96, pred_len=96,
        fc_dropout=0.0, head_dropout=0.0, patch_len=16, stride=4,
        padding_patch='end', revin=1, affine=0, subtract_last=0,
        decomposition=False, kernel_size=25, individual=False,
        output_attention=False, embed_type=0, embed='timeF', activation='gelu',
        top_k=5, num_kernels=6, distil=False, pos_embed=True, use_norm=False,
        output_attention_2=False, d_model_2=256, d_ff_2=1024, dropout_2=0.05,
        n_heads_2=8, activation_2='gelu', e_layers_2=2, channel_attention=0,
        swichchannel=False, twofilter=True, convmerge=False,
        e_layers=3, d_layers=4, n_heads=4, factor=10, d_ff=512, d_model=256,
        dropout=0.05, enc_in=13, dec_in=13, c_out=13, seg_len=24,
        weather_features_num=6, history_num=7, useweather=True,
        usenonlinearproject=True, usebottle=True, use_satell=False,
        task_name='long_term_forecast', num_workers=0, itr=1, des='Exp',
        cycle=24,
        learning_rate=1e-4, batch_size=128, patience=10, train_epochs=100,
        loss='mse', lradj='type3', pct_start=0.3, use_amp=False,
        use_gpu=True, gpu=0, use_multi_gpu=False, devices='0',
        device_ids=[0],
        is_training=1, do_predict=False, test_flop=False, inverse=True,
        train_epochs_2=100,
    )


class _MaskedModel:
    """Wrap official model module without modifying its class code."""

    def __new__(cls, inner: object, mode: str):
        import torch.nn as nn

        class _W(nn.Module):
            def __init__(self, model, mask_mode):
                super().__init__()
                self.inner_model = model
                self.mask_mode = mask_mode
                self._perm_gen = torch.Generator().manual_seed(2021)
                if mask_mode == 'static_corr':
                    # Uniform matrix summing to 1 over n*n entries (matches
                    # the softmax normalization scale over all n*n entries).
                    self.inner_model.compute_channel_correlation = (
                        self._uniform_corr
                    )
                elif mask_mode == 'permute_corr':
                    # Keep corr distribution/scale identical to full model,
                    # only shuffle sample-to-corr pairing within each batch.
                    self.inner_model.compute_channel_correlation = (
                        self._make_perm_fn(model.compute_channel_correlation)
                    )

            def _make_perm_fn(self, orig_fn):
                def _perm(dec_out):
                    c = orig_fn(dec_out)
                    idx = torch.randperm(
                        int(c.shape[0]), generator=self._perm_gen).to(c.device)
                    return c[idx]
                return _perm

            @staticmethod
            def _uniform_corr(dec_out):
                n = int(dec_out.shape[-1]) - 1
                return torch.full(
                    (int(dec_out.shape[0]), n, n), 1.0 / float(n * n),
                    device=dec_out.device, dtype=dec_out.dtype)

            def forward(self, x_enc, x_mark_enc, w_enc, x_mark_dec,
                        seq_w_nwp_hist, seq_x_hist):
                x_enc = x_enc.clone()
                seq_x_hist = seq_x_hist.clone()
                seq_w_nwp_hist = seq_w_nwp_hist.clone()
                if self.mask_mode == 'no_power':
                    x_enc = torch.cat(
                        [x_enc[:, :, :-1],
                         torch.zeros_like(x_enc[:, :, -1:])], dim=-1)
                    seq_x_hist = torch.cat(
                        [seq_x_hist[:, :, :-1],
                         torch.zeros_like(seq_x_hist[:, :, -1:])], dim=-1)
                elif self.mask_mode == 'no_hist_obs':
                    x_enc = torch.zeros_like(x_enc)
                    seq_x_hist = torch.zeros_like(seq_x_hist)
                elif self.mask_mode == 'no_history_all':
                    x_enc = torch.zeros_like(x_enc)
                    seq_x_hist = torch.zeros_like(seq_x_hist)
                    seq_w_nwp_hist = torch.zeros_like(seq_w_nwp_hist)
                return self.inner_model(
                    x_enc, x_mark_enc, w_enc, x_mark_dec,
                    seq_w_nwp_hist, seq_x_hist,
                )

        return _W(inner, mode)


def _eval_official_and_day(exp: object, model: object,
                           pq_station: str) -> dict:
    """Mirror official Exp_Main.test forward/metrics without plotting."""
    import torch
    from utils.metrics import metric

    test_data, test_loader = exp._get_data(flag='test')
    model.eval()
    preds, trues, preds_s, trues_s = [], [], [], []
    start_indices = []
    sample_offset = 0
    seq_len = int(exp.args.seq_len)
    pred_len = int(exp.args.pred_len)
    label_len = int(exp.args.label_len)
    use_weather = bool(exp.args.useweather)
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_w,
             batch_w_mark, batch_cycle, time_mark, dec_w, seq_w_nwp_hist,
             seq_x_hist) = batch
            dev = exp.device
            bx = batch_x.float().to(dev)
            by = batch_y.float().to(dev)
            bw = batch_w.float().to(dev)
            dec_w = dec_w.float().to(dev)
            if use_weather:
                dec_inp = torch.zeros(
                    by.size(0), pred_len, by.size(-1) + dec_w.size(-1)
                ).float().to(dev)
                by_label = by[:, :label_len, :]
                by_comb = torch.cat(
                    [dec_w[:, -label_len:, :], by_label], dim=-1).to(dev)
                dec_inp = torch.cat(
                    [by_comb, dec_inp], dim=1).float().to(dev)
            else:
                dec_inp = torch.zeros_like(by[:, -pred_len:, :]).float()
            out = model(bx, batch_x_mark.float().to(dev), bw,
                        dec_inp.float().to(dev),
                        seq_w_nwp_hist.float().to(dev),
                        seq_x_hist.float().to(dev))
            f_dim = -1
            out = out[:, -pred_len:, f_dim:]
            by = by[:, -pred_len:, f_dim:].to(dev)
            o_np = out.detach().cpu().numpy()
            y_np = by.detach().cpu().numpy()
            shape = y_np.shape
            o_s = test_data.inverse_transform(
                o_np.reshape(shape[0] * shape[1], -1)).reshape(shape)
            y_s = test_data.inverse_transform(
                y_np.reshape(shape[0] * shape[1], -1)).reshape(shape)
            preds.append(o_np[:, :, -1:])
            trues.append(y_np[:, :, -1:])
            preds_s.append(o_s[:, :, -1:])
            trues_s.append(y_s[:, :, -1:])
            n_b = int(bx.shape[0])
            start_indices.extend(
                range(sample_offset, sample_offset + n_b))
            sample_offset += n_b

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    preds_s = np.concatenate(preds_s, axis=0)
    trues_s = np.concatenate(trues_s, axis=0)
    preds = np.nan_to_num(preds, nan=0.0)
    trues = np.nan_to_num(trues, nan=0.0)
    preds_s = np.nan_to_num(preds_s, nan=0.0)
    trues_s = np.nan_to_num(trues_s, nan=0.0)

    m_out = metric(preds, trues)
    mae, mse, r2 = m_out[0], m_out[1], m_out[-1]
    m_out_s = metric(preds_s, trues_s)
    mae_s, mse_s = m_out_s[0], m_out_s[1]
    r2_s, rmse_s = m_out_s[-1], m_out_s[2]

    # Map each predicted step to UTC timestamps via CSV Time column and
    # PVOD parquet cosz/cap_mw to compute daytime nRMSE_cap on same preds.
    res = {
        'paper_nonreverse_r2': float(r2),
        'paper_nonreverse_mse': float(mse),
        'paper_nonreverse_mae': float(mae),
        'paper_reverse_r2': float(r2_s),
        'paper_reverse_mse_mw2': float(mse_s),
        'paper_reverse_rmse_mw': float(rmse_s),
        'paper_reverse_mae_mw': float(mae_s),
        'test_n_windows': int(preds.shape[0]),
        'test_shape': list(preds.shape),
    }

    # Recover global CSV row positions: test_data.data_x starts at border1.
    # border1 for test = len(df_raw) - num_test - seq_len
    df_csv = pd.read_csv(Path(exp.args.root_path
                              + exp.args.station_name + '.csv'))
    n_raw = len(df_csv)
    num_test = int(n_raw * 0.1)
    border1 = n_raw - num_test - seq_len
    # 'Timestamp' is UTC; 'Time' is Beijing time (UTC+8).
    t0 = pd.to_datetime(df_csv['Timestamp'])
    utc_all = []
    for i in start_indices:
        # s_begin = i in local data_x; target rows start at s_begin + seq_len.
        row_pos = border1 + i + seq_len + np.arange(pred_len)
        utc_all.append(t0.iloc[row_pos].to_numpy())
    utc_idx = pd.to_datetime(np.asarray(utc_all).reshape(-1))
    pred_df = pd.DataFrame({
        'date_time_utc': utc_idx,
        'pred_mw': preds_s.reshape(-1),
        'true_mw': trues_s.reshape(-1),
    })
    pq_path = ROOT / 'projects/pv_pvod_day_ahead/data/pvod_15min.parquet'
    cols = ['station', 'date_time_utc', 'power', 'cosz', 'cap_mw']
    pq = pd.read_parquet(pq_path, columns=cols)
    pq = pq.loc[pq['station'] == pq_station]
    assert len(pq) > 10000 and pq['date_time_utc'].is_unique
    cos85 = np.cos(np.deg2rad(85.0))
    m = pred_df.merge(
        pq, on='date_time_utc', how='left', validate='many_to_one')
    chk = m.dropna(subset=['true_mw', 'power'])
    assert len(chk) > 10000, f'too few UTC matches: {len(chk)}'
    assert float(np.max(np.abs(chk['true_mw'] - chk['power']))) < 1e-5
    day_mask = (m['cosz'] > cos85).to_numpy()
    y_day = m.loc[day_mask, 'true_mw'].to_numpy('float64')
    p_day = np.clip(m.loc[day_mask, 'pred_mw'].to_numpy('float64'), 0.0, None)
    cap_day = m.loc[day_mask, 'cap_mw'].to_numpy('float64')
    res['daytime_slots_in_windows'] = int(day_mask.sum())
    res['daytime_nrmse_cap_pct_with_overlap'] = float(
        100.0 * np.sqrt(np.mean(((p_day - y_day) / cap_day) ** 2)))
    # Also deduplicated by timestamp (one value per unique UTC timestamp).
    day_m = m.loc[day_mask].copy()
    uniq = day_m.groupby('date_time_utc').agg(
        p=('pred_mw', 'mean'), t=('true_mw', 'first'),
        cap=('cap_mw', 'first'))
    pu = np.clip(uniq['p'].to_numpy('float64'), 0.0, None)
    tu = uniq['t'].to_numpy('float64')
    cu = uniq['cap'].to_numpy('float64')
    res['daytime_nrmse_cap_pct_unique_time'] = float(
        100.0 * np.sqrt(np.mean(((pu - tu) / cu) ** 2)))
    res['daytime_unique_rows'] = int(len(uniq))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--station', default='S-1',
                        choices=('S-1', 'S-2', 'S-3', 'S-4'))
    parser.add_argument('--mode', default='full', choices=MODES)
    parser.add_argument('--max-epochs', type=int, default=100)
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--csv-dir', type=Path, default=None)
    parser.add_argument('--csv-station', default=None)
    parser.add_argument('--pv-station', default=None)
    args = parser.parse_args()

    import random
    torch.set_num_threads(8)
    from exp.exp_main import Exp_Main

    if str(ZJU_ROOT) not in os.environ.get('PYTHONPATH', '').split(
            os.pathsep):
        raise RuntimeError('Launch with PYTHONPATH and cwd set to zju_root')

    base_dir = args.out_dir or OUT_DIR
    csv_dir = args.csv_dir or (base_dir / 'csv')
    if args.csv_dir is None:
        _extract_csv(csv_dir)
    out_dir = base_dir / f'{args.station}_{args.mode}'
    ckpt_dir = out_dir / 'checkpoints'
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    csv_station = args.csv_station or args.station
    root_path = str(csv_dir.resolve()) + '/'
    sargs = _build_args(root_path, csv_station, args.mode, ckpt_dir)
    sargs.train_epochs = args.max_epochs

    fix_seed = int(sargs.random_seed)
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(fix_seed)

    # Patch args fields normally set on the use_cross_unet args object:
    sargs.use_gpu = bool(torch.cuda.is_available())
    sargs.freq = '15min'
    sargs.target = 'power'
    sargs.embed_type = 0

    t0 = time.time()
    dev_name = (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else 'cpu')
    print(f'[cu_repro] START {args.station} {args.mode} device={dev_name} '
          f'out={out_dir}', flush=True)
    exp = Exp_Main(sargs)
    # Wrap model for input ablation AFTER Exp_Main init (keeps official init).
    exp.model = _MaskedModel(exp.model, args.mode).to(exp.device)
    setting = f'officiallike_{args.station}_{args.mode}_len96'
    _ = exp.train(setting)
    # exp.train reloads best checkpoint onto self.model and returns it.
    best_model = exp.model
    st_map = {'S-1': 'station00', 'S-2': 'station01',
              'S-3': 'station07', 'S-4': 'station08'}
    pq_station = args.pv_station or st_map[args.station]
    metrics = _eval_official_and_day(exp, best_model, pq_station)
    summary = {
        'station_csv': csv_station,
        'actual_pv_station_for_daytime_mask': pq_station,
        'mode': args.mode,
        'freq': sargs.freq,
        'utc_time_col': 'Timestamp',
        'budget': {
            'train_epochs': args.max_epochs, 'patience': 10, 'lr': 1e-4,
            'lradj': 'type3', 'batch_size': 128, 'seed': 2021,
        },
        'elapsed_sec': round(time.time() - t0, 1),
        'metrics': metrics,
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('[cu_repro] DONE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
