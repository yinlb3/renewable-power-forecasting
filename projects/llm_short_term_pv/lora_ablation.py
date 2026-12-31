# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""LoRA (route C) as main-model ablation runner, single seed 20261222.

Runs the exp2 ablation grid with ``model.llm_mode=hf_lora`` as the base so
each ablation is a LoRA-model variant (contrast-clean counterpart of the
cache-route exp2). Outputs are classified under
``reports/runs/v2_lora_abl_s20261222/`` (main-actor C, single seed):

  lora_full            (reference, equals route_hf_lora)
  lora_static_prompt   prompt.kind=static
  lora_no_site         site.use_local_features=False + prompt no site
  lora_concat_fusion   site.inject_mode=concat (gate removed)
  lora_shuffled_prompt prompt.control=shuffled
  lora_no_llm          llm_mode=none with no_llm_ref_mode=hf_lora
  lora_hist            data.include_history_power=True

Usage:
  python -X utf8 projects/llm_short_term_pv/lora_ablation.py \
      --run-dir projects/llm_short_term_pv/reports/runs/v2_lora_abl_s20261222
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_v2 import _load_v2_cfg
from src.config import apply_overrides
from src.metrics_eval import compute_overall, flatten_predictions
from src.models import NwpLlmForecaster
from src.trainer import Trainer
from src.utils import set_seed, resolve_path

_P = Path(__file__).resolve().parent
_SEED = 20261222

_ENTRIES = [
    ('lora_full', {}),
    ('lora_static_prompt', {'prompt': {'kind': 'static'}}),
    ('lora_no_site', {'site': {'use_local_features': False},
                      'prompt': {'use_site_context': False}}),
    ('lora_concat_fusion', {'site': {'inject_mode': 'concat'}}),
    ('lora_shuffled_prompt', {'prompt': {'control': 'shuffled'}}),
    ('lora_no_llm', {'model': {'llm_mode': 'none',
                               'no_llm_ref_mode': 'hf_lora'}}),
    ('lora_hist', {'data': {'include_history_power': True}}),
]


def _log(path: Path, msg: str) -> None:
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with path.open('a', encoding='utf-8') as fh:
        fh.write(line + '\n')


def main() -> int:
    """Run the LoRA ablation grid and write metrics/contrasts/timing."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=_SEED)
    ap.add_argument('--skip-existing', action='store_true',
                    help='reuse preds already on disk (resume)')
    args = ap.parse_args()
    out = Path(args.run_dir)
    if out.exists() and not args.skip_existing:
        raise FileExistsError(f'Output dir exists: {out}')
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / 'run.log'
    base_cfg = _load_v2_cfg(_P / 'config_v2_base.yaml', 'per_station',
                            args.seed, 'cuda')
    base_cfg = apply_overrides(base_cfg, {
        'training': {'seeds': [args.seed]},
        'estimates': {'enabled': False},
        'metrics': {'n_boot': 2000},
        'model': {'llm_mode': 'hf_lora'},
    })
    cand = str(resolve_path(base_cfg['model']['cache_npz_path']))
    frames, timing = {}, []
    for label, ov in _ENTRIES:
        pre = out / f'{label}_s{args.seed}_preds.parquet'
        if args.skip_existing and pre.is_file():
            frames[label] = pd.read_parquet(pre)
            _log(log_path, f'REUSE {label} (preds on disk)')
            continue
        c_arm = apply_overrides(base_cfg, ov)
        from src.bundle import build_data_bundle
        from src.prompt_controls import PromptControl
        bundle = build_data_bundle(c_arm)
        set_seed(args.seed)
        ds = {k: v.copy() for k, v in bundle.datasets().items()}
        PromptControl(c_arm).apply(ds, args.seed)
        mode = c_arm['model']['llm_mode']
        if mode in ('hf_frozen', 'hf_lora'):
            from transformers import AutoTokenizer
            from src.backbones import tokenize_prompts
            tok = AutoTokenizer.from_pretrained(
                str(c_arm['model']['model_name_or_path']),
                local_files_only=True)
            mlen = int(c_arm['prompt']['max_text_tokens'])
            for d in ds.values():
                ids, mask = tokenize_prompts(d.prompt_texts, tok, mlen)
                d.set_prompt_tensors(ids, mask)
        else:
            from src.backbones import (
                build_lookup_indices, load_cache_meta_vectors,
            )
            hashes, _, _ = load_cache_meta_vectors(cand, False)
            for d in ds.values():
                d.set_prompt_lookup(build_lookup_indices(
                    hashes, d.prompt_hashes))
            c_arm = apply_overrides(c_arm, {'model': {
                'cache_npz_path': cand}})
        t0 = time.perf_counter()
        model = NwpLlmForecaster(
            c_arm, bundle.train.x_dim, bundle.train.site_dim,
            bundle.train.horizon_len, bundle.train.prompt_hashes,
            run_seed=args.seed)
        tr = Trainer(c_arm, model)
        _log(log_path, f'START {label} seed={args.seed} mode={mode}')
        hist = tr.fit(ds['train'], ds['val'], f'{label}-s{args.seed}',
                      args.seed)
        pred = tr.predict(ds['test'])
        wall = time.perf_counter() - t0
        fr = flatten_predictions(ds['test'], pred, label, c_arm)
        fr.to_parquet(out / f'{label}_s{args.seed}_preds.parquet',
                      index=False)
        frames[label] = fr
        timing.append({
            'seed': args.seed, 'model': label, 'llm_mode': mode,
            'wall_seconds': float(wall),
            'train_seconds': float(hist['fit_seconds']),
            'peak_vram_gb': max(float(hist['fit_peak_vram_gb']),
                                float(hist.get('predict_peak_vram_gb', 0.0))),
            'best_epoch': int(hist['best_epoch']),
            'epochs_ran': len(hist['train_loss']),
            'best_val_loss': float(hist['best_val_loss']),
            'learning_rate': float(hist['learning_rate']),
        })
        _log(log_path, f'DONE {label} wall={wall:.1f}s '
                       f'best_ep={hist["best_epoch"]}')
        del tr, model, bundle, ds
        del c_arm
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    labels = [l for l, _ in _ENTRIES]
    mg = frames[labels[0]][['station', 'day', 'slot', 'y', 'cap_mw',
                            'cs_index', 'lead_day', labels[0]]].copy()
    for lb in labels[1:]:
        mg = mg.merge(frames[lb][['station', 'day', 'slot', lb]],
                      on=['station', 'day', 'slot'], how='inner')
    tables = compute_overall(mg, labels, base_cfg, primary='lora_full')
    tables['overall'].to_csv(out / 'metrics_overall.csv', index=False)
    tables['bootstrap_ci'].to_csv(out / 'bootstrap_ci.csv', index=False)
    tables['contrasts'].to_csv(out / 'contrasts.csv', index=False)
    pd.DataFrame(timing).to_csv(out / 'timing.csv', index=False)
    meta = {'actor': 'C_lora', 'seed': args.seed, 'entries': labels,
            'protocol': 'per_station', 'note': 'LoRA-route ablations; '
            'single seed; 2026-12-31'}
    (out / 'run_meta.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    print('LORA_ABL_DONE', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
