# -*- coding: utf-8 -*-
# Founded: 2026-12-30
# Modified: 2026-12-30
# @author yinlb
"""Validation-only HPO for the cache route under cache_norm=center_l2.

Selects one hyperparameter set for the unified single-seed rerun. Uses only
the 42 validation windows (no test data). The cache geometry (center_l2) is
applied by the model exactly as in training. Results go to a new file
(never overwrite): reports/extensions/unified_center_l2_hpo/hpo.json

Usage:
  python -X utf8 projects/llm_short_term_pv/reports/audit/hpo_center_l2.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'projects/llm_short_term_pv'))

import numpy as np  # noqa: E402

from src.backbones import (build_lookup_indices,  # noqa: E402
                           load_cache_meta_vectors)
from src.bundle import build_data_bundle  # noqa: E402
from src.config import apply_overrides, load_config  # noqa: E402
from src.metrics_eval import flatten_predictions  # noqa: E402
from src.registry import build_model_by_key  # noqa: E402
from src.trainer import Trainer  # noqa: E402
from src.utils import set_seed  # noqa: E402

OUT_DEFAULT = (ROOT / 'projects/llm_short_term_pv/reports/extensions/'
               'unified_center_l2_hpo')


def val_nrmse(ds, preds, cfg):
    frame = flatten_predictions(ds, preds, 'm', cfg)
    e = np.sqrt(np.mean(((frame['y'] - frame['m']) / frame['cap_mw']) ** 2))
    return float(e * 100.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20261222)
    ap.add_argument('--out-dir', type=Path, default=OUT_DEFAULT)
    ap.add_argument('--max-runs', type=int, default=0,
                    help='0 = full grid')
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / 'hpo.json'
    if out_json.exists():
        raise SystemExit(f'Refusing to overwrite existing {out_json}')

    cfg = load_config(ROOT / 'projects/llm_short_term_pv/config.yaml')
    cfg = apply_overrides(cfg, {
        'estimates': {'enabled': False},
        'metrics': {'n_boot': 0},
        'training': {'learning_rate': 0.0005, 'seeds': [args.seed]},
        'model': {'cache_norm': 'center_l2'},
    })
    hashes, _, _ = load_cache_meta_vectors(
        str(ROOT / cfg['model']['cache_npz_path']), False)
    bundle = build_data_bundle(cfg)
    ds = {k: v.copy() for k, v in bundle.datasets().items()}
    for d in ds.values():
        d.set_prompt_lookup(build_lookup_indices(hashes, d.prompt_hashes))
    # grid: lr x dropout x weight_decay x d_model (24 combos)
    grid = []
    for lr in (0.0001, 0.0003, 0.0005):
        for drop in (0.0, 0.1):
            for wd in (0.0, 0.0001):
                for dm in (64, 128):
                    grid.append({'training': {'learning_rate': lr,
                                              'weight_decay': wd},
                                 'model': {'dropout': drop, 'd_model': dm}})
    if args.max_runs and args.max_runs < len(grid):
        grid = grid[:args.max_runs]
    rows = []
    for gi, ov in enumerate(grid):
        cfg_arm = apply_overrides(cfg, ov)
        set_seed(int(args.seed))
        model = build_model_by_key(
            'ours', cfg_arm, bundle.train.x_dim, bundle.train.site_dim,
            bundle.train.horizon_len, bundle.train.prompt_hashes)
        tr = Trainer(cfg_arm, model)
        hist = tr.fit(ds['train'], ds['val'], f'hpo-cl2-{gi}', int(args.seed))
        pv = tr.predict(ds['val'])
        e = val_nrmse(ds['val'], pv, cfg_arm)
        row = {
            'grid_index': gi, 'seed': int(args.seed),
            'override': ov, 'val_nrmse': e,
            'val_loss': float(hist['best_val_loss']),
            'best_epoch': int(hist['best_epoch']),
            'epochs_ran': len(hist['train_loss']),
            'fit_seconds': float(hist['fit_seconds']),
        }
        rows.append(row)
        print(json.dumps({k: row[k] for k in ('grid_index', 'val_nrmse',
                                              'val_loss', 'best_epoch',
                                              'epochs_ran', 'fit_seconds',
                                              'override')},
                         ensure_ascii=False), flush=True)
        out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                            encoding='utf-8')

    best = min(rows, key=lambda r: r['val_nrmse'])
    # stability tie-break: candidates within 0.05 pp of best -> prefer
    # larger dropout / smaller lr? keep simple: log runners-up for review.
    near = [r for r in rows if r['val_nrmse'] <= best['val_nrmse'] + 0.05]
    summary = {
        'seed': int(args.seed), 'n_runs': len(rows),
        'best': best,
        'near_best_within_0.05pp': [
            {'grid_index': r['grid_index'], 'val_nrmse': r['val_nrmse'],
             'override': r['override']} for r in near],
        'mean_fit_seconds': float(np.mean([r['fit_seconds'] for r in rows])),
    }
    (out_dir / 'hpo_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('BEST', json.dumps(best, ensure_ascii=False))
    print('SUMMARY', json.dumps(summary, ensure_ascii=False)[:600])
    return 0


if __name__ == '__main__':
    sys.exit(main())
