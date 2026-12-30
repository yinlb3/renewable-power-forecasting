"""Validation-only hyperparameter search for the main cache-route model."""
import sys, json, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'projects/llm_short_term_pv'))
import numpy as np, torch
from src.config import load_config, apply_overrides
from src.bundle import build_data_bundle
from src.backbones import build_lookup_indices, load_cache_meta_vectors
from src.registry import build_model_by_key
from src.trainer import Trainer
from src.utils import set_seed
from src.metrics_eval import flatten_predictions

def val_nrmse(ds, preds, cfg):
    frame = flatten_predictions(ds, preds, 'm', cfg)
    e = np.sqrt(np.mean(((frame['y'] - frame['m']) / frame['cap_mw']) ** 2)) * 100
    return float(e)

def run_one(cfg, bundle, override, seed, bundle_cache):
    cfg_arm = apply_overrides(cfg, override)
    set_seed(int(seed))
    ds = {k: v.copy() for k, v in bundle.datasets().items()}
    key = 'ours'
    mode = cfg_arm['model']['llm_mode']
    if mode == 'cache':
        path = str(ROOT / cfg_arm['model']['cache_npz_path'])
        hashes, _, _ = load_cache_meta_vectors(path, False)
        for d in ds.values():
            d.set_prompt_lookup(build_lookup_indices(hashes, d.prompt_hashes))
        cfg_arm = apply_overrides(cfg_arm, {'model': {'cache_npz_path': path}})
    model = build_model_by_key(key, cfg_arm, bundle.train.x_dim,
                               bundle.train.site_dim, bundle.train.horizon_len,
                               bundle.train.prompt_hashes)
    tr = Trainer(cfg_arm, model)
    hist = tr.fit(ds['train'], ds['val'], f'hpo-s{seed}', int(seed))
    pv = tr.predict(ds['val'])
    e = val_nrmse(ds['val'], pv, cfg_arm)
    return {'seed': int(seed), 'val_nrmse': e, 'val_loss': float(hist['best_val_loss']),
            'best_epoch': int(hist['best_epoch']), 'epochs_ran': len(hist['train_loss']),
            'fit_s': float(hist['fit_seconds']), 'override': override}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='lr')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', default='20261222,261230,27')
    args = ap.parse_args()
    cfg = load_config(ROOT / 'projects/llm_short_term_pv/config.yaml')
    cfg['training']['learning_rate'] = 0.0005
    cfg['training']['seeds'] = [int(x) for x in args.seeds.split(',')]
    cfg['estimates']['enabled'] = False
    bundle = build_data_bundle(cfg)
    if args.stage == 'lr':
        grid = []
        for lr in (0.0001, 0.0003, 0.0005, 0.001):
            for drop in (0.0, 0.1):
                grid.append({'training': {'learning_rate': lr},
                             'model': {'dropout': drop}})
    else:
        grid = []
        for wd in (0.0, 0.0001):
            for dm in (64, 128):
                grid.append({'training': {'weight_decay': wd},
                             'model': {'d_model': dm}})
    rows = []
    t0 = time.time()
    for ov in grid:
        vals = []
        for sd in cfg['training']['seeds']:
            r = run_one(cfg, bundle, ov, sd, {})
            rows.append(r); vals.append(r['val_nrmse'])
            print(json.dumps({k: r[k] for k in ('seed', 'val_nrmse', 'val_loss', 'best_epoch', 'epochs_ran', 'override')}, ensure_ascii=False), flush=True)
        print('SUMMARY', json.dumps(ov, ensure_ascii=False), 'mean_val_nrmse=%.4f std=%.4f' % (float(np.mean(vals)), float(np.std(vals))), flush=True)
        with open(args.out, 'w', encoding='utf-8') as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=2)
    print('done in %.1fs' % (time.time() - t0), flush=True)

if __name__ == '__main__':
    main()
