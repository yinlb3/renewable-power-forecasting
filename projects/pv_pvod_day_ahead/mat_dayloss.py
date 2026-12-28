# -*- coding: utf-8 -*-
# Founded: 2026-12-26
# Modified: 2026-12-26
# @author yinlb
"""Causal loss-mask intervention for MATNet fw-only (daytime-mask MSE).

Identical official MATNet class, hyperparameters, 200-epoch budget,
window construction and random seeds as matnet_baseline.py; changes ONLY
which time slots enter the MSE (and, per --mask-mode, the inner-val model
selection criterion). Never overwrites an existing output directory.
"""

from __future__ import annotations

import argparse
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
    / 'matnet_dayloss_business_day_ahead'
)


def _load_mod(name: str, path: Path):
    """Load module from file path without changing sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mb = _load_mod('mb_dayloss_base', HERE / 'matnet_baseline.py')
pvc = _load_mod('pvc_dayloss_base', HERE / 'pvod_forecast.py')
audit = _load_mod('audit_dayloss_base', HERE / 'audit_pvod.py')


def _build_win_with_mask(st_full: pd.DataFrame, cols: list[str],
                         cut: pd.Timestamp, mc: dict,
                         cosz_floor: float) -> dict:
    """Mirror mb._build_train_windows exactly and add daytime slot masks."""
    window = int(mc['window_steps'])
    step = int(mc['train_step_slots'])
    eps = float(mc['scaler_eps'])
    val_frac = float(mc['val_fraction'])
    st = (
        st_full.drop_duplicates('valid_bjt', keep='last')
        .sort_values('valid_bjt').reset_index(drop=True)
    )
    st_pre = st.loc[st['valid_bjt'] < cut]
    min_v, scale, mean_v = mb._scaler_stats(st_pre, cols, eps)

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
    x_raw = x_raw[finite]
    y_raw = y_raw[finite]
    cap_raw = cap_raw[finite]
    if len(cand) < 10:
        raise ValueError(f'too few complete training windows: {len(cand)}')

    # Daytime mask from identical NOAA cosz formula on window timestamps.
    flat_times = pd.Series(st['valid_bjt'].to_numpy()[idx].reshape(-1))
    lat = float(st['latitude'].iloc[0])
    lon = float(st['longitude'].iloc[0])
    cosz_win = audit._solar_cosz(flat_times, lat, lon).reshape(
        len(cand), window)
    w_all = (cosz_win > cosz_floor).astype('float32')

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
        'fit_w': w_all[fit_mask],
        'val_x': x_all[val_mask], 'val_y': y_all[val_mask],
        'val_w': w_all[val_mask],
        'min_v': min_v, 'scale': scale, 'mean_v': mean_v,
        'n_candidates': int(len(cand)),
    }


def _w_mse(pred: torch.Tensor, target: torch.Tensor,
           weight: torch.Tensor | None) -> torch.Tensor:
    """MSE with optional 0/1 daytime mask (batch-element mean)."""
    sq = (pred - target) ** 2
    if weight is None:
        return sq.mean()
    denom = torch.clamp(weight.sum(), min=1.0)
    return (sq * weight).sum() / denom


def _train_one_fold_masked(st_full: pd.DataFrame, fold: object,
                           base_fold: pd.DataFrame, cfg: dict, mc: dict,
                           dc: dict, cosz_floor: float,
                           mask_mode: str, seed: int,
                           device: torch.device) -> tuple[np.ndarray, dict]:
    """Train one fold with the selected mask mode (fixed budget)."""
    cols = [
        'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature',
        'nwp_humidity', 'nwp_windspeed', 'nwp_winddirection', 'nwp_pressure',
    ]
    st_full_st = st_full.loc[st_full['station'] == fold.station]
    cut = pd.Timestamp(fold.train_cut_bjt)
    win = _build_win_with_mask(st_full_st, cols, cut, mc, cosz_floor)
    mb._set_seed(seed)
    model = mb._make_model(mc).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(dc['lr']))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=float(dc['scheduler_factor']),
        patience=int(dc['scheduler_patience']),
        min_lr=float(dc['min_lr']),
    )
    fit_x = torch.from_numpy(win['fit_x']).to(device)
    fit_y = torch.from_numpy(win['fit_y']).to(device)
    fit_w = torch.from_numpy(win['fit_w']).to(device)
    val_x = torch.from_numpy(win['val_x']).to(device)
    val_y = torch.from_numpy(win['val_y']).to(device)
    val_w = torch.from_numpy(win['val_w']).to(device)

    epochs = int(dc['epochs'])
    bs = int(dc['batch_size'])
    eval_bs = int(dc['eval_batch_size'])
    use_val_mask = (mask_mode == 'train_and_val')

    best_val, best_state, best_ep = float('inf'), None, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(fit_x), device=device)
        for b0 in range(0, len(perm), bs):
            bi = perm[b0:b0 + bs]
            optimizer.zero_grad(set_to_none=True)
            loss = _w_mse(
                mb._fw_forward(model, fit_x[bi]), fit_y[bi], fit_w[bi])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss ep {ep}')
            loss.backward()
            optimizer.step()
        model.eval()
        vls, vn = 0.0, 0.0
        with torch.no_grad():
            for v0 in range(0, len(val_x), eval_bs):
                vx = val_x[v0:v0 + eval_bs]
                vy = val_y[v0:v0 + eval_bs]
                out = mb._fw_forward(model, vx)
                if use_val_mask:
                    vw = val_w[v0:v0 + eval_bs]
                    sq_sum = float((((out - vy) ** 2) * vw).sum().item())
                    denom = float(vw.sum().item())
                else:
                    sq_sum = float(((out - vy) ** 2).sum().item())
                    denom = float(vy.numel())
                vls += sq_sum
                vn += max(denom, 1.0)
        val_loss = vls / max(vn, 1.0)
        if val_loss < best_val:
            best_val, best_ep = val_loss, ep
            best_state = _copy_state(model.state_dict())
        scheduler.step(val_loss)
        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(f'  [{mask_mode}] epoch {ep}/{epochs} '
                  f'val={val_loss:.6f} best={best_val:.6f}@{best_ep} '
                  f'elapsed={time.time() - t0:.1f}s', flush=True)

    model.load_state_dict(best_state)
    pred, filled = mb._predict_fold_rows(
        model, st_full_st, base_fold, cols, win, dc, device)
    info = {
        'fold': str(fold.fold), 'station': str(fold.station),
        'month': str(fold.month), 'mask_mode': mask_mode,
        'train_cut_bjt': str(cut),
        'n_fit_windows': int(len(fit_x)), 'n_val_windows': int(len(val_x)),
        'epochs_run': int(epochs), 'best_epoch': int(best_ep),
        'best_val_loss': float(best_val),
        'test_nwp_filled_cells': int(filled),
        'elapsed_sec': round(time.time() - t0, 2),
    }
    return pred, info


def _copy_state(sd: dict) -> dict:
    """Deep-copy a state dict onto CPU tensors."""
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def _write_full(out_dir: Path, base: pd.DataFrame, new: pd.DataFrame,
                folds_out: pd.DataFrame, elapsed: float, dc: dict,
                cfg: dict, branch_diff: float, mask_mode: str,
                win_equiv: bool) -> None:
    """Write full 87-fold summary and bootstrap tables (new dir only)."""
    if out_dir.exists():
        raise SystemExit(f'Refusing to overwrite existing dir: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=False)
    model_col = mb.MODEL_COL
    merged = base.merge(
        new[['station', 'valid_bjt', model_col]],
        on=['station', 'valid_bjt'], how='left', validate='one_to_one')
    if len(merged) != 105083 or merged[model_col].isna().any():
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
        'mask_mode': mask_mode,
        'role': 'field_sota_nwp_only_daymask_intervention',
        'protocol': 'business_day_ahead',
        'daytime_zenith_deg': float(cfg['protocol']['daytime_zenith_deg']),
        'n': int(len(merged)), 'n_folds': int(merged['fold'].nunique()),
        'nrmse_cap_pct': rep_val,
        'ci95_low': float(ci_row['ci_low']),
        'ci95_high': float(ci_row['ci_high']),
        'seed': int(cfg['seed']),
        'window_construction_identical_to_baseline': bool(win_equiv),
        'branch_equivalence_max_abs_diff': branch_diff,
        'timing_sec': {
            'wall_total': round(elapsed, 1),
            'sum_fold_sec': round(float(folds_out['elapsed_sec'].sum()), 1),
            'mean_fold_sec': round(float(folds_out['elapsed_sec'].mean()), 2),
            'mean_best_epoch': round(float(folds_out['best_epoch'].mean()), 2),
        },
        'verification': {'recomputed_nrmse_from_parquet': recomp},
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    print(overall.round(4).to_string(index=False), flush=True)


def main() -> None:
    """Run smoke or full day-mask intervention."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--mask-mode', required=True,
        choices=['train_only', 'train_and_val'],
        help=('train_only: train MSE masked only; '
              'train_and_val: train+val masked'))
    parser.add_argument('--config', type=Path, default=HERE / 'config.yaml')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument('--fold-indices', default='')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    cfg = pvc._load_config(args.config)
    mc = dict(cfg['matnet'])
    dc = dict(cfg['matnet_dayloss'])
    if args.epochs is not None:
        dc['epochs'] = int(args.epochs)
    cosz_floor = float(
        np.cos(np.deg2rad(float(cfg['protocol']['daytime_zenith_deg']))))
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

    # Verify window arrays identical to baseline before training.
    cols = [
        'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature',
        'nwp_humidity', 'nwp_windspeed', 'nwp_winddirection', 'nwp_pressure',
    ]
    f0 = folds.iloc[0]
    st0 = st_full.loc[st_full['station'] == f0['station']]
    ref_w = mb._build_train_windows(
        st0, cols, pd.Timestamp(f0['train_cut_bjt']), mc)
    new_w = _build_win_with_mask(
        st0, cols, pd.Timestamp(f0['train_cut_bjt']), mc, cosz_floor)
    win_equiv = bool(
        np.array_equal(ref_w['fit_x'], new_w['fit_x'])
        and np.array_equal(ref_w['fit_y'], new_w['fit_y'])
        and np.array_equal(ref_w['val_x'], new_w['val_x'])
        and np.array_equal(ref_w['val_y'], new_w['val_y']))
    if not win_equiv:
        raise AssertionError('Window arrays differ from baseline construction')
    print(f'Window equivalence check PASSED; '
          f'mask_mode={args.mask_mode}', flush=True)

    t_all = time.time()
    mb._set_seed(int(cfg['seed']))
    eq_model = mb._make_model(mc)
    diff = mb._check_branch_equivalence(eq_model)
    del eq_model

    new_parts, infos = [], []
    for i, fold in enumerate(folds.itertuples(index=False), start=1):
        bfold = base.loc[base['fold'] == fold.fold].reset_index(drop=True)
        pred, info = _train_one_fold_masked(
            st_full, fold, bfold, cfg, mc, dc, cosz_floor,
            args.mask_mode, int(cfg['seed']), device)
        part = bfold[['station', 'valid_bjt']].copy()
        part[mb.MODEL_COL] = pred
        new_parts.append(part)
        infos.append(info)
        used = time.time() - t_all
        eta = used / i * (len(folds) - i)
        print(f'[{i}/{len(folds)}] {fold.fold} time={info["elapsed_sec"]:.1f}s '
              f'best_ep={info["best_epoch"]} used={used:.1f}s '
              f'eta={eta:.1f}s', flush=True)

    new = pd.concat(new_parts, ignore_index=True)
    folds_out = pd.DataFrame(infos)
    if is_smoke:
        out_dir.mkdir(parents=True, exist_ok=False)
        new.to_parquet(out_dir / 'smoke_predictions.parquet', index=False)
        folds_out.to_csv(out_dir / 'smoke_fold_summary.csv', index=False)
        print('Smoke done:', out_dir, flush=True)
    else:
        _write_full(out_dir, base, new, folds_out, time.time() - t_all,
                    dc, cfg, diff, args.mask_mode, win_equiv)


if __name__ == '__main__':
    main()
