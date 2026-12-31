# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""Single-seed route_hf_lora run with the literature-default override.

Applies config_v2_lora.yaml on top of the v2 base config for one
route_hf_lora entry (seed 20261222) and writes preds/meta/timing to a new
run dir so it can be paired against the existing v2_main_s20261222 entry.

Usage:
  python -X utf8 projects/llm_short_term_pv/run_lora_cmp.py \
      --run-dir projects/llm_short_term_pv/reports/runs/v2_lora_lit_s20261222
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

from run_v2 import _load_v2_cfg
from src.config import apply_overrides, save_json
from src.metrics_eval import flatten_predictions
from src.models import NwpLlmForecaster
from src.trainer import Trainer
from src.utils import resolve_path, set_seed

_P = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=20261222)
    args = ap.parse_args()
    out = Path(args.run_dir)
    if out.exists():
        raise FileExistsError(f'run dir exists: {out}')
    out.mkdir(parents=True)
    with (_P / 'config_v2_lora.yaml').open('r', encoding='utf-8') as fh:
        ov = yaml.safe_load(fh) or {}
    cfg = _load_v2_cfg(_P / 'config_v2_base.yaml', 'per_station',
                       args.seed, 'cuda')
    cfg = apply_overrides(cfg, {'training': {'seeds': [args.seed]},
                                'estimates': {'enabled': False},
                                'metrics': {'n_boot': 0}})
    cfg = apply_overrides(cfg, ov)
    cand = str(resolve_path(cfg['model']['cache_npz_path']))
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
    t0 = time.perf_counter()
    model = NwpLlmForecaster(
        cfg, bundle.train.x_dim, bundle.train.site_dim,
        bundle.train.horizon_len, bundle.train.prompt_hashes,
        run_seed=args.seed)
    tr = Trainer(cfg, model)
    print(f'START lora_lit seed={args.seed} '
          f'lr={cfg["training"]["learning_rate"]}'
          f' wd={cfg["training"]["weight_decay"]}'
          f' dropout={cfg["model"]["lora_dropout"]}'
          f' targets={cfg["model"]["lora_target_substrings"]}', flush=True)
    hist = tr.fit(ds['train'], ds['val'], f'lora_lit-s{args.seed}', args.seed)
    pred = tr.predict(ds['test'])
    hist.update(tr.stats)
    wall = time.perf_counter() - t0
    label = 'route_hf_lora'
    fr = flatten_predictions(ds['test'], pred, label, cfg)
    fr.to_parquet(out / f'exp3_{label}_s{args.seed}_preds.parquet',
                  index=False)
    meta = {
        'tag': 'exp3', 'label': label, 'seed': args.seed,
        'overrides': ov, 'rows': int(len(fr)),
        'config_fp': None, 'timing': {
            'seed': args.seed, 'model': label, 'wall_seconds': float(wall),
            'train_seconds': float(hist['fit_seconds']),
            'predict_seconds': float(hist.get('predict_seconds', 0.0)),
            'peak_vram_gb': max(float(hist['fit_peak_vram_gb']),
                                float(hist['predict_peak_vram_gb'])),
            'best_epoch': int(hist['best_epoch']),
            'epochs_ran': len(hist['train_loss']),
            'best_val_loss': float(hist['best_val_loss']),
            'learning_rate': float(hist['learning_rate']),
            'weight_decay': float(hist['weight_decay']),
        },
    }
    (out / f'exp3_{label}_s{args.seed}_meta.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    save_json(out / 'run_meta.json', {
        'note': 'lora_lit single-seed comparison run',
        'seed': args.seed, 'overrides': ov, 'config_fp': None,
        'tokenizer_len_ok': True})
    print(f'LORA_LIT_DONE wall={wall:.1f}s best_ep={hist["best_epoch"]}',
          flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
