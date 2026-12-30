# -*- coding: utf-8 -*-
# Founded: 2026-12-30
# Modified: 2026-12-30
# @author yinlb
"""Exponential LR range test for the cache and frozen routes."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.backbones import (
    build_lookup_indices, load_cache_meta_vectors, tokenize_prompts,
)
from src.bundle import build_data_bundle
from src.config import apply_overrides, load_config
from src.registry import build_model_by_key
from src.trainer import Trainer
from src.utils import ensure_new_dir, set_seed

_ARMS = ('ours_full', 'route_hf_frozen')


def _arm_config(cfg: dict, label: str, cache_path: Path | None) -> dict:
    """Return the arm configuration with explicit cache path."""
    if label == 'ours_full':
        if cache_path is not None:
            cfg = apply_overrides(cfg, {
                'model': {'cache_npz_path': str(cache_path)}})
        if not str(cfg['model']['cache_npz_path']):
            raise ValueError('ours_full requires model.cache_npz_path')
        return cfg
    return apply_overrides(cfg, {'model': {'llm_mode': 'hf_frozen'}})


def _prepare_train_dataset(cfg_arm: dict, label: str):
    """Build the training dataset and attach arm-specific prompts."""
    bundle = build_data_bundle(cfg_arm)
    ds = bundle.train.copy()
    if label == 'ours_full':
        hashes, _, _ = load_cache_meta_vectors(
            str(cfg_arm['model']['cache_npz_path']), False)
        ds.set_prompt_lookup(
            build_lookup_indices(hashes, ds.prompt_hashes))
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            str(cfg_arm['model']['model_name_or_path']),
            local_files_only=True)
        ids, mask = tokenize_prompts(
            ds.prompt_texts, tok,
            int(cfg_arm['prompt']['max_text_tokens']))
        ds.set_prompt_tensors(ids, mask)
    return ds


def _summarize(df: pd.DataFrame, window: int) -> dict:
    """Compute smoothed-loss anchors and a divergence bound."""
    loss = df['loss'].to_numpy(dtype=float)
    lr = df['lr'].to_numpy(dtype=float)
    smooth = (pd.Series(loss).rolling(window, min_periods=window)
              .mean().to_numpy())
    finite = np.isfinite(smooth)
    out = {'window': int(window)}
    raw_finite = np.isfinite(loss)
    if raw_finite.any():
        raw_idx = int(np.argmin(np.where(raw_finite, loss, np.inf)))
        out['best_raw_loss'] = float(loss[raw_idx])
        out['lr_at_best_raw'] = float(lr[raw_idx])
    if not finite.any():
        out['best_smoothed_loss'] = None
        return out
    best_idx = int(np.argmin(np.where(finite, smooth, np.inf)))
    best = float(smooth[best_idx])
    out['best_smoothed_loss'] = best
    out['lr_at_best_smoothed'] = float(lr[best_idx])
    later = np.arange(len(loss)) > best_idx
    bad = later & (~np.isfinite(smooth) | (smooth > 2.0 * best))
    out['divergence_lr'] = (
        float(lr[int(np.argmax(bad))]) if bad.any() else None)
    within = finite & (np.arange(len(loss)) <= best_idx)
    within &= smooth <= 1.05 * best
    out['upper_5pct_lr'] = (
        float(lr[int(np.argmax(np.where(within, lr, -np.inf)))])
        if within.any() else None)
    return out


def _plot(df: pd.DataFrame, summary: dict, out_png: Path) -> bool:
    """Save a log-scale LR vs loss figure when matplotlib is present."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f'[lr_range] plot skipped: {type(exc).__name__}: {exc}',
              flush=True)
        return False
    lr = df['lr'].to_numpy(dtype=float)
    loss = df['loss'].to_numpy(dtype=float)
    window = int(summary['window'])
    smooth = (pd.Series(loss).rolling(window, min_periods=window)
              .mean().to_numpy())
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.semilogx(lr, loss, alpha=0.25, label='batch loss')
    ax.semilogx(lr, smooth, label=f'smoothed ({window})')
    best_lr = summary.get('lr_at_best_smoothed')
    if best_lr:
        ax.axvline(best_lr, color='tab:red', linestyle='--',
                   label=f'min smoothed lr={best_lr:.2e}')
    ax.set_xlabel('learning rate')
    ax.set_ylabel('masked daytime MSE (unit target)')
    ax.set_title(str(summary.get('label', '')))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return True


def _run(args: argparse.Namespace) -> int:
    """Run one exponential LR sweep into a brand-new output dir."""
    pdir = Path(__file__).resolve().parent
    cfg = load_config(args.config)
    if args.cache is not None:
        cache_path = Path(args.cache)
        if not cache_path.is_absolute():
            cache_path = pdir.parents[1] / cache_path
        cfg = apply_overrides(cfg, {
            'model': {'cache_npz_path': str(cache_path)}})
    cfg_arm = _arm_config(cfg, args.label, None)
    out_dir = ensure_new_dir(Path(args.out_dir))
    seed = int(args.seed if args.seed is not None else cfg['seed'])
    set_seed(seed)
    print(f'[lr_range] label={args.label} seed={seed} '
          f'epochs={args.epochs}', flush=True)
    ds = _prepare_train_dataset(cfg_arm, args.label)
    print(f'[lr_range] train samples={len(ds)}', flush=True)
    model = build_model_by_key(
        'ours', cfg_arm, ds.x_dim, ds.site_dim, ds.horizon_len,
        ds.prompt_hashes)
    trainer = Trainer(cfg_arm, model)
    t_cfg = cfg_arm['training']
    loader = trainer._loader(ds, int(t_cfg['batch_size']), True)
    steps_per_epoch = len(loader)
    total = int(args.epochs) * steps_per_epoch
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=float(args.start_lr),
        weight_decay=float(t_cfg['weight_decay']))
    ratio = float(args.end_lr) / float(args.start_lr)

    def _factor(step: int) -> float:
        frac = min(max(step, 0), total - 1) / max(total - 1, 1)
        return ratio ** frac

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _factor)
    scaler = torch.amp.GradScaler('cuda', enabled=trainer._use_amp)
    records = []
    step = 0
    nonfinite_step = None
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    model.train()
    stop = False
    for ep in range(1, int(args.epochs) + 1):
        for batch in loader:
            lr_now = float(opt.param_groups[0]['lr'])
            xb = {k: v.to(trainer._device) for k, v in batch.items()
                  if isinstance(v, torch.Tensor)}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',
                                enabled=trainer._use_amp):
                pred = model(xb)
                loss = trainer._loss(pred, xb['y'], xb['mask'])
            if not torch.isfinite(loss):
                records.append({'step': step, 'epoch': ep,
                                'lr': lr_now, 'loss': float('nan')})
                nonfinite_step = step
                stop = True
                break
            if trainer._use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
            else:
                loss.backward()
            if trainer._clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    trainer._clip)
            if trainer._use_amp:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()
            records.append({'step': step, 'epoch': ep, 'lr': lr_now,
                            'loss': float(loss.detach().item())})
            step += 1
            every = max(1, total // 20)
            if step % every == 0 or step == total:
                sm = pd.Series([r['loss'] for r in records])
                tail = sm.tail(int(args.window)).mean()
                print(f'[lr_range] {step}/{total} lr={lr_now:.3e} '
                      f'loss_tail={tail:.6f}', flush=True)
        if stop:
            break
    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(records)
    df.to_csv(out_dir / 'lr_range.csv', index=False)
    summary = _summarize(df, max(3, int(args.window)))
    summary.update({
        'label': args.label, 'seed': seed,
        'epochs': int(args.epochs), 'steps_per_epoch': steps_per_epoch,
        'steps_ran': int(len(df)), 'total_planned_steps': total,
        'batch_size': int(t_cfg['batch_size']),
        'start_lr': float(args.start_lr),
        'end_lr': float(args.end_lr),
        'nonfinite_step': nonfinite_step,
        'elapsed_seconds': elapsed,
        'peak_vram_gb': (
            torch.cuda.max_memory_allocated() / 1e9
            if torch.cuda.is_available() else 0.0),
        'trainable_params': int(sum(
            p.numel() for p in model.parameters() if p.requires_grad)),
        'total_params': int(sum(p.numel() for p in model.parameters())),
        'cache_npz_path': str(cfg_arm['model']['cache_npz_path']),
    })
    plot_ok = _plot(df, summary, out_dir / 'lr_range.png')
    summary['plot_saved'] = bool(plot_ok)
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def main() -> int:
    """Parse CLI arguments and run one LR range test."""
    pdir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description='Exponential LR range test (cache/frozen routes).')
    parser.add_argument('--config', type=Path,
                        default=pdir / 'config.yaml')
    parser.add_argument('--label', choices=_ARMS, required=True)
    parser.add_argument('--out-dir', type=Path, required=True,
                        help='New output dir (must not exist).')
    parser.add_argument('--cache', type=Path, default=None,
                        help='Optional cache npz overriding config.')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--start-lr', type=float, default=1e-6)
    parser.add_argument('--end-lr', type=float, default=1e-2)
    parser.add_argument('--window', type=int, default=15)
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()
    return _run(args)


if __name__ == '__main__':
    sys.exit(main())
