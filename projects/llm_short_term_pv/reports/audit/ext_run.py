"""Extension experiment runner (audit fixes + new experiments).

Runs named suites into reports/extensions/<suite>/ without touching the
frozen formal run directories. Uses effective frozen LR 5e-4 unless overridden.
"""
import sys, json, time, argparse, copy
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'projects/llm_short_term_pv'))
import numpy as np, pandas as pd, torch
from src.config import load_config, apply_overrides
from src.bundle import build_data_bundle
from src.backbones import build_lookup_indices, load_cache_meta_vectors
from src.registry import build_model_by_key
from src.trainer import Trainer
from src.utils import set_seed
from src.metrics_eval import flatten_predictions, compute_overall

EXT = ROOT / 'projects/llm_short_term_pv/reports/extensions'

def _cfg():
    cfg = load_config(ROOT / 'projects/llm_short_term_pv/config.yaml')
    cfg['training']['learning_rate'] = 0.0005
    cfg['training']['seeds'] = [20261222, 261230, 27, 823, 9102]
    cfg['estimates']['enabled'] = False
    cfg['metrics']['n_boot'] = 2000
    return cfg

def _prepare_tokens(cfg_arm, ds_copies):
    mode = cfg_arm['model']['llm_mode']
    if mode == 'cache':
        path = Path(str(cfg_arm['model']['cache_npz_path']))
        if not path.is_absolute():
            path = ROOT / path
        hashes, _, _ = load_cache_meta_vectors(str(path), False)
        for d in ds_copies.values():
            d.set_prompt_lookup(build_lookup_indices(hashes, d.prompt_hashes))
        cfg_arm = apply_overrides(cfg_arm, {'model': {'cache_npz_path': str(path)}})
    elif mode in ('hf_frozen', 'hf_lora'):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            str(cfg_arm['model']['model_name_or_path']), local_files_only=True)
        from src.backbones import tokenize_prompts
        mlen = int(cfg_arm['prompt']['max_text_tokens'])
        for d in ds_copies.values():
            ids, m = tokenize_prompts(d.prompt_texts, tok, mlen)
            d.set_prompt_tokens(ids, m)
    return cfg_arm

def _bundle_key(cfg_arm):
    keep = {
        'split': {k: cfg_arm['split'][k] for k in ('mode', 'pos1', 'pos2', 'embargo_steps', 'window_days', 'window_stride_days')},
        'data': {k: cfg_arm['data'][k] for k in ('include_history_power',)},
        'prompt': {k: cfg_arm['prompt'][k] for k in ('kind', 'use_site_context')},
    }
    return json.dumps(keep, sort_keys=True)

def run_suite(name, entries, cfg=None, only_seeds=None, save_preds=True):
    from src.metrics_eval import merge_model_predictions
    cfg = cfg or _cfg()
    out = EXT / name
    out.mkdir(parents=True, exist_ok=True)
    seeds = only_seeds or cfg['training']['seeds']
    bundles = {}
    fd_by_seed = {}
    timing_rows = []
    t0 = time.time()
    for entry in entries:
        label = entry['label']
        base = apply_overrides(cfg, entry.get('cfg_overrides', {}))
        bkey = _bundle_key(base)
        if bkey not in bundles:
            bundles[bkey] = build_data_bundle(base)
        bundle = bundles[bkey]
        for seed in seeds:
            base_cfg = base
            if entry.get('random_backbone'):
                base_cfg = apply_overrides(base_cfg, {'model': {'random_init_backbone': True}})
            set_seed(int(seed))
            ds_copies = {k: v.copy() for k, v in bundle.datasets().items()}
            from src.prompt_controls import PromptControl
            PromptControl(base_cfg).apply(ds_copies, int(seed))
            base_cfg = _prepare_tokens(base_cfg, ds_copies)
            model = build_model_by_key(entry.get('key', 'ours'), base_cfg,
                                       bundle.train.x_dim, bundle.train.site_dim,
                                       bundle.train.horizon_len,
                                       bundle.train.prompt_hashes)
            tr = Trainer(base_cfg, model)
            desc = f'{name}-{label}-s{seed}'
            hist = tr.fit(ds_copies['train'], ds_copies['val'], desc, int(seed))
            preds = tr.predict(ds_copies['test'])
            frame = flatten_predictions(ds_copies['test'], preds, label, base_cfg)
            fd_by_seed.setdefault(int(seed), {})[label] = frame
            timing_rows.append({
                'suite': name, 'label': label, 'seed': int(seed),
                'best_epoch': hist.get('best_epoch', -1),
                'epochs_ran': len(hist.get('train_loss', [])),
                'best_val_loss': hist.get('best_val_loss'),
                'fit_seconds': hist.get('fit_seconds'),
                'peak_vram_gb': max(float(hist.get('fit_peak_vram_gb', 0)),
                                    float(hist.get('predict_peak_vram_gb', 0))),
                'trainable_params': int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                'learning_rate': hist.get('learning_rate'),
            })
            del tr, model
            torch.cuda.empty_cache()
            print(f'[{name}] {label} s{seed} done ({time.time()-t0:.0f}s) val_nrmse=?', flush=True)
    labels = [e['label'] for e in entries]
    primary = entries[0].get('primary_label', labels[0])
    mrows, csum_rows, long_parts = [], [], []
    for seed in seeds:
        mg = merge_model_predictions(fd_by_seed[int(seed)], labels)
        long = mg.melt(id_vars=['station','day','slot','y','cap_mw','cs_index','lead_day'],
                       value_vars=labels, var_name='model', value_name='pred')
        long['seed'] = int(seed); long['suite'] = name
        long_parts.append(long)
        tables = compute_overall(mg, labels, cfg, primary=primary)
        ov = tables['overall'].copy(); ov['seed'] = int(seed); mrows.append(ov)
        co = tables['contrasts'].copy()
        if len(co):
            co['seed'] = int(seed)
            co['sig'] = (co['ci_low_pp'] * co['ci_high_pp']) > 0
            co['better'] = co['diff_pp'] < 0
            csum_rows.append(co)
        print(f'[{name}] seed {seed} nrmse:', {m: round(float(ov.set_index('model').loc[m,'nrmse_cap_pct']),3) for m in labels}, flush=True)
    tdf = pd.DataFrame(timing_rows); tdf.to_csv(out / 'timing.csv', index=False)
    if save_preds:
        pd.concat(long_parts, ignore_index=True).to_parquet(out / f'{name}_preds_long.parquet', index=False)
    mdf = pd.concat(mrows, ignore_index=True)
    mdf.to_csv(out / 'metrics_overall.csv', index=False)
    summ = mdf.groupby('model')['nrmse_cap_pct'].agg(['mean','std','count']).reset_index()
    summ['mae_mw'] = mdf.groupby('model')['mae_mw'].mean().values
    summ['r2'] = mdf.groupby('model')['r2'].mean().values
    summ = summ.sort_values('mean')
    summ.to_csv(out / 'metrics_summary.csv', index=False)
    if csum_rows:
        cdf = pd.concat(csum_rows, ignore_index=True)
        cdf.to_csv(out / 'contrasts_seedwise.csv', index=False)
        cagg = cdf.groupby('contrast').agg(mean_diff_pp=('diff_pp','mean'), std_diff_pp=('diff_pp','std'),
                                           sig_seeds=('sig','sum'), better_seeds=('better','sum'),
                                           n=('seed','count')).reset_index()
        cagg.to_csv(out / 'contrasts_summary.csv', index=False)
        print(cagg.to_string(index=False), flush=True)
    print(summ.to_string(index=False), flush=True)
    return mdf

if __name__ == '__main__':
    print('module helper')
