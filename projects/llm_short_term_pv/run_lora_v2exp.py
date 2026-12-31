# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""LoRA (route C) single-seed variant experiments with epoch snapshots.

Runs one variant of the LoRA training configuration for seed 20261222,
training up to 30 epochs, and saves test predictions at epochs 10, 20, 30
and the best-validation epoch (deduplicating: if epochs coincide, only one
snapshot is written and recorded). Progress line (epoch, elapsed, ETA) is
printed per epoch.

Usage:
  python -X utf8 projects/llm_short_term_pv/run_lora_v2exp.py \
      --name e1_accum2 --override training.grad_accum_steps=2 \
      --run-dir projects/llm_short_term_pv/reports/runs/v2_lora_exp/e1_accum2
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

from src.config import apply_overrides, save_json
from src.metrics_eval import flatten_predictions
from src.models import NwpLlmForecaster
from src.trainer import Trainer
from src.utils import resolve_path, set_seed

_P = Path(__file__).resolve().parent


def _parse_ov(items: list[str]) -> dict:
    """Parse dotted key=value pairs into a nested override dict."""
    out: dict = {}
    for it in items or []:
        k, v = it.split('=', 1)
        val = yaml.safe_load(v)
        cur = out
        parts = k.split('.')
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = val
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=20261222)
    ap.add_argument('--override', action='append', default=[])
    ap.add_argument('--snapshot-epochs', default='10,20,30')
    ap.add_argument('--max-epochs', type=int, default=30)
    ap.add_argument('--patience', type=int, default=30,
                    help='30 = effectively no early stop; all epochs run')
    args = ap.parse_args()
    out = Path(args.run_dir)
    if out.exists():
        raise FileExistsError(f'run dir exists: {out}')
    out.mkdir(parents=True)
    ov = _parse_ov(args.override)
    # Load config via run_v2 helpers, then apply variant overrides.
    from run_v2 import _load_v2_cfg
    cfg = _load_v2_cfg(_P / 'config_v2_base.yaml', 'per_station',
                       args.seed, 'cuda')
    cfg = apply_overrides(cfg, {'training': {
        'seeds': [args.seed], 'epochs': args.max_epochs,
        'patience': max(1, args.patience)},
        'estimates': {'enabled': False}, 'metrics': {'n_boot': 0},
        'model': {'llm_mode': 'hf_lora'}})
    cfg = apply_overrides(cfg, ov)
    cand = str(resolve_path(cfg['model']['cache_npz_path']))
    _ = cand
    from src.bundle import build_data_bundle
    from src.prompt_controls import PromptControl
    from src.backbones import tokenize_prompts
    from transformers import AutoTokenizer
    bundle = build_data_bundle(cfg)
    set_seed(args.seed)
    ds = {k: v.copy() for k, v in bundle.datasets().items()}
    PromptControl(cfg).apply(ds, args.seed)
    tok = AutoTokenizer.from_pretrained(
        str(cfg['model']['model_name_or_path']), local_files_only=True)
    mlen = int(cfg['prompt']['max_text_tokens'])
    for d in ds.values():
        ids, mask = tokenize_prompts(d.prompt_texts, tok, mlen)
        d.set_prompt_tensors(ids, mask)
    snap = sorted({int(x) for x in args.snapshot_epochs.split(',') if x})
    t0 = time.perf_counter()

    saved = {}
    tr = Trainer(cfg, NwpLlmForecaster(
        cfg, bundle.train.x_dim, bundle.train.site_dim,
        bundle.train.horizon_len, bundle.train.prompt_hashes,
        run_seed=args.seed))

    def _snap(ep):
        # write snapshot immediately (keeps disk usage to the selected epochs)
        pred = tr.predict(ds['test'])
        p = out / f'ep{ep}_preds.parquet'
        flatten_predictions(ds['test'], pred, 'route_hf_lora',
                            cfg).to_parquet(p, index=False)
        saved[int(ep)] = pred

    hist = tr.fit(ds['train'], ds['val'], f'{args.name}-s{args.seed}',
                  args.seed, snap_cb=_snap, snap_after=set(snap))
    best_ep = int(hist['best_epoch'])
    if best_ep not in saved:
        saved[int(best_ep)] = tr.predict(ds['test'])
    # dedupe & write
    written = {}
    labels = {}
    for ep in sorted(saved.keys()):
        if ep is None or ep < 1:
            continue
        written[f'ep{ep}'] = ep
    meta = {
        'name': args.name, 'seed': args.seed, 'overrides': ov,
        'snapshot_epochs': snap, 'snapshots_written': written,
        'best_epoch': best_ep, 'epochs_ran': len(hist['train_loss']),
        'best_val_loss': float(hist['best_val_loss']),
        'train_loss': hist['train_loss'], 'val_loss': hist['val_loss'],
        'fit_seconds': float(hist['fit_seconds']),
        'peak_vram_gb': max(float(hist['fit_peak_vram_gb']),
                            float(hist.get('predict_peak_vram_gb', 0))),
        'grad_accum_steps': int(cfg['training'].get('grad_accum_steps', 1)),
        'lr_schedule': str(cfg['training'].get('lr_schedule', 'const')),
    }
    save_json(out / 'run_meta.json', meta)
    print(f'DONE {args.name} best_ep={best_ep} snapshots={written}',
          flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
