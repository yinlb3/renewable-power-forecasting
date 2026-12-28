# -*- coding: utf-8 -*-
# Founded: 2026-12-28
# Modified: 2026-12-28
# @author yinlb
"""Target min-max scaling ablation for MATNet fw-only (not primary).

Preserves the official MATNet class, hyperparameters, all-96-slot MSE and
fixed epoch budget of matnet_baseline.py, and changes ONLY the training
target scaling from y / cap_mw (capacity per-unit with Sigmoid) to min-max
on pre-cutoff training power, inverse-transformed back to MW at inference.
Input NWP windows are asserted identical to matnet_baseline.py. Never
overwrites an existing output directory; pass a new --out-dir to run.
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
DEFAULT_OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'matnet_minmax_target_business_day_ahead'
)


def _load_mod(name: str, path: Path):
    """Load module from file path without changing sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mb = _load_mod('mb_minmax_base', HERE / 'matnet_baseline.py')
pvc = _load_mod('pvc_minmax_base', HERE / 'pvod_forecast.py')


def _mm_xform(arr: np.ndarray, min_v: np.ndarray,
              max_v: np.ndarray) -> np.ndarray:
    """Min-max transform on non-constant columns (zero-span stays 0)."""
    span = max_v - min_v
    out = arr - min_v
    mask = span != 0
    out[..., mask] = out[..., mask] / span[mask]
    return out


def _build_win_minmax(st_full: pd.DataFrame, cols: list[str],
                      cut: pd.Timestamp, mc: dict) -> dict:
    """Mirror mb._build_train_windows with min-max target scaling."""
    window = int(mc['window_steps'])
    step = int(mc['train_step_slots'])
    val_frac = float(mc['val_fraction'])
    st = (
        st_full.drop_duplicates('valid_bjt', keep='last')
        .sort_values('valid_bjt')
        .reset_index(drop=True)
    )
    st_pre = st.loc[st['valid_bjt'] < cut]
    vals = st_pre[cols].to_numpy('float64')
    min_v = np.nanmin(vals, axis=0)
    max_v = np.nanmax(vals, axis=0)
    mean_v = np.nanmean(vals, axis=0)
    power_min = float(st_pre['power'].min())
    power_span = float(st_pre['power'].max()) - power_min
    if power_span <= 0:
        raise ValueError(f'non-positive power range: {power_span}')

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

    x_all = _mm_xform(x_raw, min_v, max_v).astype('float32')
    y_all = ((y_raw - power_min) / power_span).astype('float32')
    return {
        'fit_x': x_all[fit_mask], 'fit_y': y_all[fit_mask],
        'val_x': x_all[val_mask], 'val_y': y_all[val_mask],
        'min_v': min_v, 'max_v': max_v, 'mean_v': mean_v,
        'power_min': power_min, 'power_span': power_span,
        'n_candidates': int(len(cand)),
    }


def _predict_fold_mm(model: torch.nn.Module, st_full: pd.DataFrame,
                     test_meta: pd.DataFrame, cols: list[str],
                     win: dict, mc: dict,
                     device: torch.device) -> tuple[np.ndarray, int]:
    """Predict exact test_meta rows and inverse min-max target to MW."""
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
    blocks, times_out = [], []
    filled = 0
    for day in days:
        grid = pd.date_range(day, periods=window, freq='15min')
        raw = st_idx[cols].reindex(grid)
        filled += int(raw.isna().sum().sum())
        filled_df = raw.ffill().fillna(pd.Series(win['mean_v'], index=cols))
        arr = filled_df.to_numpy('float64')
        if not np.isfinite(arr).all():
            raise ValueError('non-finite NWP after train-mean fill')
        blocks.append(
            _mm_xform(arr, win['min_v'], win['max_v']).astype('float32'))
        times_out.append(grid)
    x_np = np.stack(blocks, axis=0)
    t_np = np.concatenate(times_out, axis=0)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_np), bs):
            xb = torch.from_numpy(x_np[i:i + bs]).to(device)
            out.append(mb._fw_forward(model, xb).cpu().numpy())
    pred_norm = np.concatenate(out, axis=0).reshape(-1)
    pred_df = pd.DataFrame({
        'valid_bjt': pd.to_datetime(t_np),
        'pred': pred_norm * win['power_span'] + win['power_min'],
    })
    merged = meta[['valid_bjt']].merge(
        pred_df, on='valid_bjt', how='left', validate='one_to_one')
    if merged['pred'].isna().any():
        raise AssertionError('test rows not covered by predicted blocks')
    cap_test = meta['cap_mw'].to_numpy('float64')
    pred = merged['pred'].to_numpy('float64')
    hi = cap_test if bool(mc['clip_to_cap']) else None
    pred = np.clip(pred, 0.0, hi)
    if not np.isfinite(pred).all():
        raise ValueError('non-finite MATNet predictions')
    return pred, filled


def _train_one_fold_mm(st_full: pd.DataFrame, fold: object,
                       base_fold: pd.DataFrame, mc: dict, epochs: int,
                       batch_size: int, seed: int,
                       device: torch.device) -> tuple[np.ndarray, dict]:
    """Train one fold on all slots with min-max target scaling."""
    cols = [
        'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature',
        'nwp_humidity', 'nwp_windspeed', 'nwp_winddirection', 'nwp_pressure',
    ]
    st_st = st_full.loc[st_full['station'] == fold.station]
    cut = pd.Timestamp(fold.train_cut_bjt)
    win = _build_win_minmax(st_st, cols, cut, mc)
    mb._set_seed(seed)
    model = mb._make_model(mc).to(device)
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
            loss = F.mse_loss(mb._fw_forward(model, fit_x[bi]), fit_y[bi])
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
                    mb._fw_forward(model, vx), vy, reduction='sum').item())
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
                f'elapsed={time.time() - t0:.1f}s', flush=True)

    if best_state is None:
        raise RuntimeError('no valid model state recorded')
    model.load_state_dict(best_state)
    pred, filled = _predict_fold_mm(
        model, st_st, base_fold, cols, win, mc, device)
    info = {
        'fold': str(fold.fold), 'station': str(fold.station),
        'month': str(fold.month), 'train_cut_bjt': str(cut),
        'n_fit_windows': int(len(fit_x)), 'n_val_windows': int(len(val_x)),
        'epochs_run': int(epochs), 'best_epoch': int(best_ep),
        'best_val_loss': float(best_val),
        'test_nwp_filled_cells': int(filled),
        'elapsed_sec': round(time.time() - t0, 2),
    }
    return pred, info


def _write_full(out_dir: Path, base: pd.DataFrame, new: pd.DataFrame,
                folds_out: pd.DataFrame, elapsed: float, mc: dict,
                cfg: dict, branch_diff: float) -> None:
    """Write full summary and bootstrap tables into a new directory."""
    if out_dir.exists():
        raise SystemExit(f'Refusing to overwrite existing dir: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=False)
    model_col = mb.MODEL_COL
    merged = base.merge(
        new[['station', 'valid_bjt', model_col]],
        on=['station', 'valid_bjt'], how='left', validate='one_to_one')
    n_expected = int(cfg['stage_diag']['expected_primary_rows'])
    if len(merged) != n_expected or merged[model_col].isna().any():
        raise AssertionError(f'coverage failed: {len(merged)}')
    models = [model_col] + list(pvc.MODELS)
    rows = [{'model': m, **pvc._basic_metrics(merged, m)} for m in models]
    overall = pd.DataFrame(rows).sort_values('nrmse_cap_pct').reset_index(
        drop=True)
    ci, contrast = pvc.core_bootstrap.paired_bootstrap(
        merged, int(cfg['protocol']['n_bootstrap']),
        int(cfg['protocol']['bootstrap_seed']), models,
        bases=[model_col, 'lgbm_full', 'linear_sw_cosz'],
    )
    ci['nrmse_point'] = ci['model'].map(
        overall.set_index('model')['nrmse_cap_pct'])
    merged.to_parquet(out_dir / 'predictions.parquet', index=False)
    folds_out.to_csv(out_dir / 'fold_summary.csv', index=False)
    overall.to_csv(out_dir / 'metrics_overall.csv', index=False)
    ci.to_csv(out_dir / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(out_dir / 'bootstrap_contrast.csv', index=False)

    saved = pd.read_parquet(out_dir / 'predictions.parquet')
    err = (saved[model_col] - saved['y']) / saved['cap_mw']
    recomp = float(100.0 * np.sqrt(np.mean(err.to_numpy('float64') ** 2)))
    rep_val = float(
        overall.loc[overall['model'] == model_col, 'nrmse_cap_pct'].iloc[0])
    if abs(recomp - rep_val) > 1e-10:
        raise AssertionError('parquet recompute mismatch')
    ci_row = ci[ci['model'] == model_col].iloc[0]
    summary = {
        'model': model_col,
        'role': 'target_scaling_ablation_not_primary',
        'target_scaling': 'minmax_train_power',
        'loss_mask': 'all_slots_mse',
        'protocol': 'business_day_ahead',
        'n': int(len(merged)), 'n_folds': int(merged['fold'].nunique()),
        'nrmse_cap_pct': rep_val,
        'ci95_low': float(ci_row['ci_low']),
        'ci95_high': float(ci_row['ci_high']),
        'seed': int(cfg['seed']),
        'branch_equivalence_max_abs_diff': branch_diff,
        'input_windows_identical_to_baseline': True,
        'train_params_used': {
            'epochs': int(mc['epochs']),
            'batch_size': int(mc['batch_size']),
            'train_step_slots': int(mc['train_step_slots']),
        },
        'timing_sec': {
            'wall_total': round(elapsed, 1),
            'sum_fold_sec': round(float(folds_out['elapsed_sec'].sum()), 1),
            'mean_fold_sec': round(float(folds_out['elapsed_sec'].mean()), 2),
            'mean_best_epoch': round(
                float(folds_out['best_epoch'].mean()), 2),
        },
        'verification': {'recomputed_nrmse_from_parquet': recomp},
        'deviation_notes': [
            'Only target scaling differs from matnet_baseline.py: power is '
            'min-max scaled on pre-cutoff rows and inverse-transformed to '
            'MW at inference, then clipped to [0, cap_mw].',
            'All 96 window slots (day and night) remain in MSE; daytime '
            'masks from mat_dayloss.py are NOT applied.',
            'NWP input min-max scaling and chronological inner validation '
            'are identical to matnet_baseline.py.',
        ],
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8')
    print(overall.round(4).to_string(index=False), flush=True)


def main() -> None:
    """Run smoke or full target min-max scaling ablation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'config.yaml')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument(
        '--fold-indices', default='',
        help='Optional comma-separated 0-based fold indices (smoke only)')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--train-step-slots', type=int, default=None)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    cfg = pvc._load_config(args.config)
    mc = dict(cfg['matnet'])
    epochs = int(args.epochs if args.epochs is not None else mc['epochs'])
    batch_size = int(
        args.batch_size if args.batch_size is not None else mc['batch_size'])
    step_slots = int(
        args.train_step_slots if args.train_step_slots is not None
        else mc['train_step_slots'])
    mc['epochs'], mc['batch_size'], mc['train_step_slots'] = (
        epochs, batch_size, step_slots)
    fold_idx = [int(x) for x in args.fold_indices.split(',') if x.strip()]
    is_smoke = args.limit_folds > 0 or bool(fold_idx)
    out_dir = args.out_dir
    if out_dir.exists():
        raise SystemExit(f'Refusing to overwrite existing dir: {out_dir}')

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    use_cuda = args.device == 'cuda' and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    base = pd.read_parquet(pvc._prediction_path(cfg, 'business_day_ahead'))
    fpath = Path(cfg['paths']['reports']) / 'business_day_ahead'
    folds = pd.read_csv(fpath / 'fold_summary.csv')
    if fold_idx:
        folds = folds.iloc[fold_idx].copy().reset_index(drop=True)
    elif args.limit_folds > 0:
        folds = folds.head(args.limit_folds).copy()
    st_full = pd.read_parquet(cfg['paths']['processed'])
    st_full['valid_bjt'] = pd.to_datetime(st_full['valid_bjt'])

    cols = [
        'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature',
        'nwp_humidity', 'nwp_windspeed', 'nwp_winddirection', 'nwp_pressure',
    ]
    f0 = folds.iloc[0]
    st0 = st_full.loc[st_full['station'] == f0['station']]
    cut0 = pd.Timestamp(f0['train_cut_bjt'])
    ref_w = mb._build_train_windows(st0, cols, cut0, mc)
    mm_w = _build_win_minmax(st0, cols, cut0, mc)
    if not (np.array_equal(ref_w['fit_x'], mm_w['fit_x'])
            and np.array_equal(ref_w['val_x'], mm_w['val_x'])):
        raise AssertionError('Input windows differ from baseline')
    print('Input NWP window equivalence check PASSED', flush=True)

    t_all = time.time()
    mb._set_seed(int(cfg['seed']))
    eq_model = mb._make_model(mc)
    diff = mb._check_branch_equivalence(eq_model)
    del eq_model
    print(
        f'MATNet min-max target start folds={len(folds)} epochs={epochs} '
        f'batch={batch_size} step_slots={step_slots} device={device} '
        f'branch_equiv_diff={diff}', flush=True)

    new_parts, infos = [], []
    for i, fold in enumerate(folds.itertuples(index=False), start=1):
        bfold = base.loc[base['fold'] == fold.fold].reset_index(drop=True)
        pred, info = _train_one_fold_mm(
            st_full, fold, bfold, mc, epochs, batch_size,
            int(cfg['seed']), device)
        part = bfold[['station', 'valid_bjt']].copy()
        part[mb.MODEL_COL] = pred
        new_parts.append(part)
        infos.append(info)
        used = time.time() - t_all
        eta = used / i * (len(folds) - i)
        print(
            f'[{i}/{len(folds)}] {fold.fold} nrmse_test_rows={len(bfold)} '
            f'time={info["elapsed_sec"]:.1f}s '
            f'best_ep={info["best_epoch"]} '
            f'used={used:.1f}s eta={eta:.1f}s', flush=True)
    new = pd.concat(new_parts, ignore_index=True)
    folds_out = pd.DataFrame(infos)
    if is_smoke:
        out_dir.mkdir(parents=True, exist_ok=False)
        new.to_parquet(out_dir / 'smoke_predictions.parquet', index=False)
        folds_out.to_csv(out_dir / 'smoke_fold_summary.csv', index=False)
        print(f'Smoke done (no reports written): {out_dir}', flush=True)
    else:
        _write_full(
            out_dir, base, new, folds_out, time.time() - t_all, mc, cfg, diff)


if __name__ == '__main__':
    main()
