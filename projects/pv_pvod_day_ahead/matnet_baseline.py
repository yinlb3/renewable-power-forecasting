# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-24
# @author yinlb
"""MATNet fw-only real-NWP adaptation on the unified business protocol.

Uses the official MATNet class (MIT, CoSBi.dev, arco-group/MATNet) without
pytorch_lightning: input is only target-block real WRF NWP (7 columns),
output is capacity-normalized power in [0, 1] (Sigmoid) times cap_mw.
Official model kwargs, Adam lr, ReduceLROnPlateau and best-val selection
over a fixed epoch budget are preserved; protocol legality, business
cutoffs, chronological inner validation and PVOD fields are adaptations.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / 'config.yaml'
DEFAULT_OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports/matnet_nwp_business_day_ahead'
)
SMOKE_OUT = ROOT / 'projects/pv_pvod_day_ahead/logs/matnet_smoke'
MODEL_CORE_PATH = (
    ROOT / 'projects/pv_pvod_day_ahead/local_src/MATNet_src/model_core.py'
)
UPSTREAM_COMMIT = '4e897186045fefbee687fb459692da985dec3918'
MODEL_COL = 'matnet_fw'
OFFICIAL_SEED = 42


def _load_module(name: str, path: Path):
    """Load a Python module by file path without changing sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load module: {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs identically per fold."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fw_forward(model: torch.nn.Module,
                x_fw: torch.Tensor) -> torch.Tensor:
    """Exact fw-only branch of official MATNet SoftAttention forward."""
    trg_wx = model.target_weather_input(x_fw)
    trg_wx = trg_wx.permute(0, 2, 1)
    trg_wx = model.linear3(trg_wx)
    trg_wx = trg_wx.permute(0, 2, 1)[:, -1, :]
    return model.fc2(trg_wx)


def _check_branch_equivalence(model: torch.nn.Module) -> float:
    """Verify fast fw-only path equals official full forward on zeros."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        x1 = torch.zeros(4, model.n_steps_in, model.ap_features)
        x2 = torch.zeros(4, model.n_steps_in, model.hw_features)
        x3 = torch.rand(4, model.n_steps_out, model.tw_features) + 0.05
        ref = model(x1, x2, x3)
        fast = _fw_forward(model, x3)
        diff = float(torch.max(torch.abs(ref - fast)).item())
    if was_training:
        model.train()
    if diff > 1e-6:
        raise AssertionError(f'fw branch mismatch: {diff}')
    return diff


def _scaler_stats(st_pre: pd.DataFrame, cols: list[str],
                  eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit min-max scaler on pre-cutoff rows only."""
    vals = st_pre[cols].to_numpy('float64')
    min_v = np.nanmin(vals, axis=0)
    max_v = np.nanmax(vals, axis=0)
    mean_v = np.nanmean(vals, axis=0)
    scale = np.maximum(max_v - min_v, eps)
    return min_v, scale, mean_v


def _build_train_windows(st_full: pd.DataFrame, cols: list[str],
                         cut: pd.Timestamp, mc: dict) -> dict:
    """Build legal pre-cutoff blocks with disjoint chronological val."""
    window = int(mc['window_steps'])
    step = int(mc['train_step_slots'])
    eps = float(mc['scaler_eps'])
    val_frac = float(mc['val_fraction'])
    st = (
        st_full.drop_duplicates('valid_bjt', keep='last')
        .sort_values('valid_bjt')
        .reset_index(drop=True)
    )
    st_pre = st.loc[st['valid_bjt'] < cut]
    min_v, scale, mean_v = _scaler_stats(st_pre, cols, eps)

    times = st['valid_bjt'].to_numpy()
    n = len(st)
    cand = np.arange(0, n - window + 1, step, dtype='int64')
    step_15m = np.timedelta64(15, 'm')
    ok = (
        (times[cand + window - 1] - times[cand] == (window - 1) * step_15m)
        & (times[cand + window - 1] < np.datetime64(cut, 'ns'))
    )
    cand = cand[ok]
    idx = cand[:, None] + np.arange(window)[None, :]
    x_raw = st[cols].to_numpy('float64')[idx]
    y_raw = st['power'].to_numpy('float64')[idx]
    cap_raw = st['cap_mw'].to_numpy('float64')[idx]
    finite = (
        np.isfinite(x_raw).all(axis=(1, 2))
        & np.isfinite(y_raw).all(axis=1)
        & np.isfinite(cap_raw).all(axis=1)
    )
    cand = cand[finite]
    idx = idx[finite]
    if len(cand) < 10:
        raise ValueError(f'too few complete training windows: {len(cand)}')

    split_pos = min(max(1, int(len(cand) * (1.0 - val_frac))),
                    len(cand) - 1)
    val_start = times[cand[split_pos]]
    fit_mask = times[cand + window - 1] < val_start
    val_mask = times[cand] >= val_start
    if fit_mask.sum() < 4 or val_mask.sum() < 1:
        fit_mask = np.ones(len(cand), dtype=bool)
        val_mask = np.zeros(len(cand), dtype=bool)

    x_all = ((x_raw - min_v) / scale).astype('float32')
    y_all = (y_raw / cap_raw[:, :1]).astype('float32')
    return {
        'fit_x': x_all[fit_mask], 'fit_y': y_all[fit_mask],
        'val_x': x_all[val_mask], 'val_y': y_all[val_mask],
        'min_v': min_v, 'scale': scale, 'mean_v': mean_v,
        'n_candidates': int(len(cand)),
    }


def _predict_fold_rows(model: torch.nn.Module, st_full: pd.DataFrame,
                       test_meta: pd.DataFrame, cols: list[str],
                       win: dict, mc: dict, device: torch.device,
                       ) -> tuple[np.ndarray, int]:
    """Predict exact test_meta rows from target-block NWP windows."""
    window = int(mc['window_steps'])
    bs = int(mc['eval_batch_size'])
    st_idx = (
        st_full.drop_duplicates('valid_bjt', keep='last')
        .sort_values('valid_bjt')
        .set_index('valid_bjt')
    )
    meta = test_meta.copy()
    meta['_day_key'] = pd.to_datetime(meta['valid_bjt']).dt.floor('D')
    days = sorted(meta['_day_key'].unique().tolist())
    blocks, times_out, filled = [], [], 0
    for day in days:
        grid = pd.date_range(day, periods=window, freq='15min')
        raw = st_idx[cols].reindex(grid)
        filled += int(raw.isna().sum().sum())
        filled_df = raw.ffill().fillna(pd.Series(win['mean_v'], index=cols))
        arr = filled_df.to_numpy('float64')
        if not np.isfinite(arr).all():
            raise ValueError('non-finite NWP after train-mean fill')
        blocks.append(((arr - win['min_v']) / win['scale']).astype('float32'))
        times_out.append(grid)
    x_np = np.stack(blocks, axis=0)
    t_np = np.concatenate(times_out, axis=0)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_np), bs):
            xb = torch.from_numpy(x_np[i:i + bs]).to(device)
            out.append(_fw_forward(model, xb).cpu().numpy())
    pred_norm = np.concatenate(out, axis=0).reshape(-1)
    pred_df = pd.DataFrame({'valid_bjt': pd.to_datetime(t_np)})
    station_cap = float(test_meta['cap_mw'].iloc[0])
    pred_df['pred'] = pred_norm * station_cap
    merged = meta[['valid_bjt']].merge(
        pred_df, on='valid_bjt', how='left', validate='one_to_one'
    )
    if merged['pred'].isna().any():
        raise AssertionError('test rows not covered by predicted blocks')
    cap_test = meta['cap_mw'].to_numpy('float64')
    pred = merged['pred'].to_numpy('float64')
    if bool(mc['clip_to_cap']):
        pred = np.clip(pred, 0.0, cap_test)
    else:
        pred = np.clip(pred, 0.0, None)
    if not np.isfinite(pred).all():
        raise ValueError('non-finite MATNet predictions')
    return pred, filled


def _train_one_fold(st_full: pd.DataFrame,
                    fold: object, base_fold: pd.DataFrame, mc: dict,
                    epochs: int, batch_size: int, step_slots: int,
                    seed: int, device: torch.device) -> tuple:
    """Train one fold under fixed epoch budget and score test rows."""
    mc_run = dict(mc, train_step_slots=step_slots)
    cut = pd.Timestamp(fold.train_cut_bjt)
    cols = [
        'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature',
        'nwp_humidity', 'nwp_windspeed', 'nwp_winddirection', 'nwp_pressure',
    ]
    st_full_st = st_full.loc[st_full['station'] == fold.station]
    win = _build_train_windows(st_full_st, cols, cut, mc_run)
    _set_seed(seed)
    model = _make_model(mc).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(mc['lr']))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=float(mc['scheduler_factor']),
        patience=int(mc['scheduler_patience']),
        min_lr=float(mc['min_lr']),
    )

    fit_x = torch.from_numpy(win['fit_x']).to(device)
    fit_y = torch.from_numpy(win['fit_y']).to(device)
    val_x = torch.from_numpy(win['val_x']).to(device)
    val_y = torch.from_numpy(win['val_y']).to(device)
    best_val, best_state, best_ep = float('inf'), None, 0
    t0 = time.time()
    eval_bs = int(mc['eval_batch_size'])

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(fit_x), device=device)
        for b0 in range(0, len(perm), batch_size):
            bi = perm[b0:b0 + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(_fw_forward(model, fit_x[bi]), fit_y[bi])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss ep {ep}')
            loss.backward()
            optimizer.step()
        model.eval()
        vls, vn = 0.0, 0
        with torch.no_grad():
            for v0 in range(0, len(val_x), eval_bs):
                vx = val_x[v0:v0 + eval_bs]
                vy = val_y[v0:v0 + eval_bs]
                vl = float(F.mse_loss(
                    _fw_forward(model, vx), vy, reduction='sum'
                ).item())
                vls += vl
                vn += int(vy.numel())
        val_loss = vls / max(vn, 1)
        if val_loss < best_val:
            best_val, best_ep = val_loss, ep
            best_state = copy.deepcopy(model.state_dict())
        scheduler.step(val_loss)
        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(
                f'  epoch {ep}/{epochs} val={val_loss:.6f} '
                f'best={best_val:.6f}@{best_ep} '
                f'elapsed={time.time() - t0:.1f}s',
                flush=True,
            )

    if best_state is None:
        raise RuntimeError('no valid model state recorded')
    model.load_state_dict(best_state)
    pred, filled = _predict_fold_rows(
        model, st_full_st, base_fold, cols, win, mc_run, device
    )
    info = {
        'fold': str(fold.fold), 'station': str(fold.station),
        'month': str(fold.month), 'train_cut_bjt': str(cut),
        'n_fit_windows': int(len(fit_x)), 'n_val_windows': int(len(val_x)),
        'epochs_run': int(epochs), 'best_epoch': int(best_ep),
        'best_val_loss': float(best_val),
        'test_nwp_filled_cells': int(filled),
        'elapsed_sec': round(time.time() - t0, 2),
    }
    return pred, info, best_val


def _make_model(mc: dict) -> torch.nn.Module:
    """Instantiate official MATNet class with configured dimensions."""
    mod = _load_module('matnet_official_core', MODEL_CORE_PATH)
    return mod.MATNet(
        hw_features=int(mc['hw_features']),
        fw_features=int(mc['fw_features']),
        pv_features=int(mc['pv_features']),
        n_steps_in=int(mc['window_steps']),
        n_steps_out=int(mc['window_steps']),
        d_model=int(mc['d_model']),
        num_heads=int(mc['num_heads']),
        num_layers=int(mc['num_layers']),
        dim_feedforward=int(mc['dim_feedforward']),
        dropout=float(mc['dropout']),
        interpolation=str(mc['interpolation']),
        interp_factor=int(mc['interp_factor']),
        fusion=str(mc['fusion']),
    )


def _write_full(out_dir: Path, base: pd.DataFrame, new: pd.DataFrame,
                folds_out: pd.DataFrame, elapsed: float, mc: dict,
                cfg: dict, branch_diff: float) -> None:
    """Merge onto primary frame, write tables and verify parquet nRMSE."""
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = base.merge(
        new[['station', 'valid_bjt', MODEL_COL]],
        on=['station', 'valid_bjt'], how='left', validate='one_to_one',
    )
    if len(merged) != 105083 or merged[MODEL_COL].isna().any():
        raise AssertionError(f'coverage failed: {len(merged)}')
    pvc_path = HERE / 'pvod_forecast.py'
    pvc = _load_module('pv_case_forecast', pvc_path)
    models = [MODEL_COL] + list(pvc.MODELS)
    rows = [{'model': m, **pvc._basic_metrics(merged, m)} for m in models]
    overall = pd.DataFrame(rows).sort_values('nrmse_cap_pct').reset_index(
        drop=True
    )
    ci, contrast = pvc.core_bootstrap.paired_bootstrap(
        merged, int(cfg['protocol']['n_bootstrap']),
        int(cfg['protocol']['bootstrap_seed']), models,
        bases=[MODEL_COL, 'lgbm_full', 'linear_sw_cosz'],
    )
    ci['nrmse_point'] = ci['model'].map(
        overall.set_index('model')['nrmse_cap_pct']
    )
    merged.to_parquet(out_dir / 'predictions.parquet', index=False)
    folds_out.to_csv(out_dir / 'fold_summary.csv', index=False)
    overall.to_csv(out_dir / 'metrics_overall.csv', index=False)
    ci.to_csv(out_dir / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(out_dir / 'bootstrap_contrast.csv', index=False)

    saved = pd.read_parquet(out_dir / 'predictions.parquet')
    err = (saved[MODEL_COL] - saved['y']) / saved['cap_mw']
    recomp = float(100.0 * np.sqrt(np.mean(err.to_numpy('float64') ** 2)))
    rep_val = float(
        overall.loc[overall['model'] == MODEL_COL, 'nrmse_cap_pct'].iloc[0]
    )
    if abs(recomp - rep_val) > 1e-10:
        raise AssertionError(
            f'parquet recompute mismatch {recomp} vs {rep_val}'
        )
    ci_row = ci[ci['model'] == MODEL_COL].iloc[0]
    summary = {
        'model': MODEL_COL,
        'role': 'field_sota_nwp_only_adaptation',
        'paper': (
            'Tortora et al. (2026), MATNet: multi-level fusion transformer-'
            'based model for day-ahead PV generation forecasting, Front. '
            'Artif. Intell., doi:10.3389/frai.2026.1891798'
        ),
        'official_repo': 'https://github.com/arco-group/MATNet',
        'official_commit': UPSTREAM_COMMIT,
        'official_license': 'MIT (CoSBi.dev)',
        'protocol': 'business_day_ahead',
        'n': int(len(merged)), 'n_folds': int(merged['fold'].nunique()),
        'nrmse_cap_pct': rep_val,
        'ci95_low': float(ci_row['ci_low']),
        'ci95_high': float(ci_row['ci_high']),
        'seed': int(cfg['seed']), 'official_seed': OFFICIAL_SEED,
        'train_params_used': {
            'epochs': int(mc['epochs']),
            'batch_size': int(mc['batch_size']),
            'train_step_slots': int(mc['train_step_slots']),
        },
        'branch_equivalence_max_abs_diff': branch_diff,
        'timing_sec': {
            'wall_total': round(elapsed, 1),
            'sum_fold_sec': round(float(folds_out['elapsed_sec'].sum()), 1),
            'mean_fold_sec': round(float(folds_out['elapsed_sec'].mean()), 2),
            'mean_best_epoch': round(float(folds_out['best_epoch'].mean()), 2),
        },
        'verification': {
            'recomputed_nrmse_from_parquet': recomp,
            'matches_metrics_csv': True,
        },
        'deviation_notes': [
            'Uses official MATNet nn.Module only (pytorch_lightning not '
            'installed); native PyTorch training loop reproduces Adam, '
            'MSE loss, ReduceLROnPlateau and best-val checkpoint choice.',
            'Only the target-weather branch is trained/evaluated: '
            'fw_features 33 -> 7 PVOD NWP fields (GHI, DNI, T, RH, wind '
            'speed/direction, pressure); pv and hw branches zero/unused '
            '(exact equivalence to official forward verified).',
            'Original paper fw input is future observed weather proxy '
            '(oracle), replaced here by real historical WRF NWP forecasts.',
            'Resolution and horizon adapted from hourly 24 steps to 15-min '
            '96 steps; output is capacity-normalized power with Sigmoid '
            'and clipped to [0, cap_mw].',
            'Official random 80/20 split replaced by disjoint chronological '
            'validation inside each training cutoff (fit window end < '
            'val window start < train_cut) to prevent label leakage.',
            'Training seed uses project seed 20261222 (official used 42); '
            'official budget runs all epochs without early stopping and '
            'selects best inner-val checkpoint.',
        ],
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    print(overall.round(4).to_string(index=False), flush=True)


def main() -> None:
    """Run smoke or full MATNet fw-only adaptation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument(
        '--fold-indices', default='',
        help='Optional comma-separated 0-based fold indices (smoke only)',
    )
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--train-step-slots', type=int, default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    pvc = _load_module('pv_case_forecast', HERE / 'pvod_forecast.py')
    cfg = pvc._load_config(args.config)
    mc = dict(cfg['matnet'])
    epochs = int(args.epochs if args.epochs is not None else mc['epochs'])
    batch_size = int(
        args.batch_size if args.batch_size is not None else mc['batch_size']
    )
    step_slots = int(
        args.train_step_slots if args.train_step_slots is not None
        else mc['train_step_slots']
    )
    mc['epochs'], mc['batch_size'], mc['train_step_slots'] = (
        epochs, batch_size, step_slots
    )
    fold_idx = [
        int(x) for x in args.fold_indices.split(',') if x.strip()
    ]
    is_smoke = args.limit_folds > 0 or bool(fold_idx)
    out_dir = args.out_dir
    if is_smoke and out_dir == DEFAULT_OUT:
        out_dir = SMOKE_OUT
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        parser.error(f'output directory is not empty: {out_dir}')

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(
        'cuda' if args.device == 'cuda' and torch.cuda.is_available() else 'cpu'
    )
    base = pd.read_parquet(pvc._prediction_path(cfg, 'business_day_ahead'))
    fpath = Path(cfg['paths']['reports']) / 'business_day_ahead'
    folds = pd.read_csv(fpath / 'fold_summary.csv')
    if fold_idx:
        folds = folds.iloc[fold_idx].copy().reset_index(drop=True)
    elif args.limit_folds > 0:
        folds = folds.head(args.limit_folds).copy()
    st_full = pd.read_parquet(cfg['paths']['processed'])
    st_full['valid_bjt'] = pd.to_datetime(st_full['valid_bjt'])
    # Keep all station NWP slots for 96-step grid construction; evaluation
    # is aligned strictly to base daytime rows via test_meta.

    t_all = time.time()
    _set_seed(int(cfg['seed']))
    eq_model = _make_model(mc)
    diff = _check_branch_equivalence(eq_model)
    del eq_model
    print(
        f'MATNet fw-only start folds={len(folds)} epochs={epochs} '
        f'batch={batch_size} step_slots={step_slots} device={device} '
        f'branch_equiv_diff={diff}', flush=True,
    )

    new_parts, infos = [], []
    for i, fold in enumerate(folds.itertuples(index=False), start=1):
        bfold = base.loc[base['fold'] == fold.fold].reset_index(drop=True)
        pred, info, _ = _train_one_fold(
            st_full, fold, bfold, mc, epochs, batch_size, step_slots,
            int(cfg['seed']), device,
        )
        part = bfold[['station', 'valid_bjt']].copy()
        part[MODEL_COL] = pred
        new_parts.append(part)
        infos.append(info)
        used = time.time() - t_all
        eta = used / i * (len(folds) - i)
        print(
            f'[{i}/{len(folds)}] {fold.fold} nrmse_test_rows={len(bfold)} '
            f'time={info["elapsed_sec"]:.1f}s best_ep={info["best_epoch"]} '
            f'used={used:.1f}s eta={eta:.1f}s', flush=True,
        )
    new = pd.concat(new_parts, ignore_index=True)
    folds_out = pd.DataFrame(infos)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not is_smoke:
        _write_full(
            out_dir, base, new, folds_out, time.time() - t_all, mc, cfg, diff
        )
    else:
        new.to_parquet(out_dir / 'smoke_predictions.parquet', index=False)
        folds_out.to_csv(out_dir / 'smoke_fold_summary.csv', index=False)
        print(f'Smoke done (no reports written): {out_dir}', flush=True)


if __name__ == '__main__':
    main()
