# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""V2 validation-only HPO recheck (seed 20261222, 42 val windows).

Under v2 code (fixed center_l2 train-only geometry, deterministic kernels,
run-seed random bank) reruns the 24-combo grid lr x dropout x wd x d_model
on the validation split only (no test data), then confirms the chosen
config's val nRMSE. Writes to a new directory; never overwrites.

Usage:
  python -X utf8 projects/llm_short_term_pv/reports/audit/hpo_v2.py \
      --out-dir projects/llm_short_term_pv/reports/extensions/v2_hpo
"""
import argparse
import json
import sys
from pathlib import Path

_P = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_P))

import numpy as np  # noqa: E402

from run_v2 import _load_v2_cfg  # noqa: E402
from src.backbones import (  # noqa: E402
    build_lookup_indices, load_cache_meta_vectors,
)
from src.bundle import build_data_bundle  # noqa: E402
from src.config import apply_overrides  # noqa: E402
from src.metrics_eval import flatten_predictions  # noqa: E402
from src.models import NwpLlmForecaster  # noqa: E402
from src.trainer import Trainer  # noqa: E402
from src.utils import resolve_path, set_seed  # noqa: E402


def _val_nrmse(ds, preds, cfg):
    fr = flatten_predictions(ds, preds, 'm', cfg)
    e = np.sqrt(np.mean(((fr['y'] - fr['m']) / fr['cap_mw']) ** 2)) * 100.0
    return float(e)


def main() -> int:
    """Run the 24-combo validation grid and write summary JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=20261222)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    out_json = out / 'hpo.json'
    if out_json.exists():
        raise SystemExit(f'Refusing to overwrite {out_json}')
    cfg = _load_v2_cfg(_P / 'config_v2_base.yaml', 'per_station',
                       args.seed, 'cuda')
    cfg = apply_overrides(cfg, {'estimates': {'enabled': False},
                                'metrics': {'n_boot': 0}})
    cache = str(resolve_path(cfg['model']['cache_npz_path']))
    hashes, _, _ = load_cache_meta_vectors(cache, False)
    bundle = build_data_bundle(cfg)
    ds = {k: v.copy() for k, v in bundle.datasets().items()}
    for d in ds.values():
        d.set_prompt_lookup(build_lookup_indices(hashes, d.prompt_hashes))
    grid = []
    for lr in (0.0001, 0.0003, 0.0005):
        for drop in (0.0, 0.1):
            for wd in (0.0, 0.0001):
                for dm in (64, 128):
                    grid.append({'training': {'learning_rate': lr,
                                              'weight_decay': wd},
                                 'model': {'dropout': drop, 'd_model': dm}})
    rows = []
    for gi, ov in enumerate(grid):
        c_arm = apply_overrides(cfg, ov)
        c_arm = apply_overrides(c_arm, {'model': {
            'cache_norm_fit_hashes': list(bundle.train.prompt_hashes),
            'cache_npz_path': cache}})
        set_seed(args.seed)
        model = NwpLlmForecaster(
            c_arm, bundle.val.x_dim, bundle.val.site_dim,
            bundle.val.horizon_len, bundle.train.prompt_hashes,
            run_seed=args.seed)
        tr = Trainer(c_arm, model)
        hist = tr.fit(ds['train'], ds['val'], f'hpo-v2-{gi}', args.seed)
        pv = tr.predict(ds['val'])
        row = {'grid_index': gi, 'seed': args.seed, 'override': ov,
               'val_nrmse': _val_nrmse(ds['val'], pv, c_arm),
               'val_loss': float(hist['best_val_loss']),
               'best_epoch': int(hist['best_epoch']),
               'epochs_ran': len(hist['train_loss']),
               'fit_seconds': float(hist['fit_seconds'])}
        rows.append(row)
        print(json.dumps({k: row[k] for k in (
            'grid_index', 'val_nrmse', 'best_epoch', 'epochs_ran',
            'fit_seconds', 'override')}, ensure_ascii=False), flush=True)
        out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                            encoding='utf-8')
    best = min(rows, key=lambda r: r['val_nrmse'])
    near = [r for r in rows if r['val_nrmse'] <= best['val_nrmse'] + 0.05]
    summary = {
        'seed': args.seed, 'n_runs': len(rows), 'best': best,
        'near_best_within_0.05pp': [
            {'grid_index': r['grid_index'], 'val_nrmse': r['val_nrmse'],
             'override': r['override']} for r in near],
        'mean_fit_seconds': float(np.mean([r['fit_seconds'] for r in rows])),
        'selected_v2_base': {'training': {'learning_rate': 0.0001,
                                          'weight_decay': 0.0},
                             'model': {'dropout': 0.1, 'd_model': 128}},
    }
    (out / 'hpo_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('BEST', json.dumps(best, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
