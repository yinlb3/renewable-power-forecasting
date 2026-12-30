# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""V2 unified-protocol experiment CLI (per_station / global_calendar).

Runs exp1-4 in one new run directory, sequentially by seed, with one frozen
v2 hyperparameter set, fixed ArtifactReuse fingerprints (reuse disabled by
default), and per-seed timing logs. The experiment plan is built from
``config_v2_base.yaml`` plus the requested protocol.

Examples:
  python -X utf8 projects/llm_short_term_pv/run_v2.py --mode list
  python -X utf8 projects/llm_short_term_pv/run_v2.py --mode exp \
      --protocol per_station \
      --config-v2 projects/llm_short_term_pv/config_v2_base.yaml \
      --seeds 20261222 --exp 1,2,3,4 \
      --run-dir projects/llm_short_term_pv/reports/runs/<new_dir>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.bundle import DataBundle, build_data_bundle
from src.config import apply_overrides, load_config
from src.experiments import build_plan
from src.metrics_eval import (
    compute_overall, compute_strata, flatten_predictions,
    merge_model_predictions,
)
from src.prompt_controls import PromptControl
from src.registry import build_model_by_key
from src.trainer import Trainer
from src.utils import resolve_path, set_seed

_P = Path(__file__).resolve().parent
_SEED_LOG_DIR = (Path(__file__).resolve().parents[2] / '.workbuddy'
                 / 'goal' / 'logs')
_DEFAULT_BASE = _P / 'config_v2_base.yaml'
_GC_CACHE = ('projects/llm_short_term_pv/reports/cache/'
             'qwen35_2b_prompt_cache_gc_merged.npz')


def _load_v2_cfg(base_yaml: Path, protocol: str, seed: int,
                device: str | None = None) -> dict:
    """Load canonical + local config, then apply the v2 base overrides."""
    cfg = load_config(_P / 'config.yaml')
    ov = {}
    if base_yaml.is_file():
        import yaml
        with Path(base_yaml).open('r', encoding='utf-8') as fh:
            ov = yaml.safe_load(fh) or {}
    cfg = apply_overrides(cfg, ov)
    split_ov = {'mode': protocol}
    if protocol == 'per_station':
        split_ov['window_stride_days'] = 1
    proto_ov = {'split': split_ov,
                'training': {'seeds': [int(seed)]}}
    if protocol == 'global_calendar':
        proto_ov['model'] = {'cache_npz_path': _GC_CACHE}
    cfg = apply_overrides(cfg, proto_ov)
    if device:
        cfg['training']['device'] = device
    return cfg


def _seed_logger(seed: int, tag: str):
    """Return a print function also appending to the goal log file."""
    _SEED_LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = _SEED_LOG_DIR / f'v2_{tag}_s{seed}.log'

    def log(msg: str) -> None:
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        with path.open('a', encoding='utf-8') as fh:
            fh.write(line + '\n')
    return log


def _prepare_tokens(cfg_arm: dict, key: str, datasets: dict,
                    cache_override: list) -> None:
    """Set cache lookup or tokenize prompts for the arm (ours only)."""
    if key != 'ours':
        return
    mode = cfg_arm['model']['llm_mode']
    m_cfg = cfg_arm['model']
    ref_cache = (mode == 'none'
                 and bool(m_cfg['no_llm_match_params'])
                 and str(m_cfg['no_llm_ref_mode']) == 'cache')
    if mode == 'cache':
        path = str(resolve_path(cfg_arm['model']['cache_npz_path']))
        cache_override.append(path)
        from src.backbones import build_lookup_indices, load_cache_meta_vectors
        hashes, _, _ = load_cache_meta_vectors(path, bool(
            m_cfg['allow_toy_backbone']))
        for ds in datasets.values():
            ds.set_prompt_lookup(build_lookup_indices(
                hashes, ds.prompt_hashes))
    elif ref_cache:
        cache_override.append(str(resolve_path(
            cfg_arm['model']['cache_npz_path'])))
    elif mode in ('hf_frozen', 'hf_lora'):
        from src.backbones import tokenize_prompts
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            str(cfg_arm['model']['model_name_or_path']),
            local_files_only=True)
        mlen = int(cfg_arm['prompt']['max_text_tokens'])
        for ds in datasets.values():
            ids, m = tokenize_prompts(ds.prompt_texts, tok, mlen)
            ds.set_prompt_tensors(ids, m)


def _run_one(cfg: dict, entry: dict, seed: int, bundle: DataBundle,
            log) -> tuple:
    """Train one plan entry for one seed; returns (frame, timing dict)."""
    base_cfg = apply_overrides(cfg, entry['overrides'])
    if base_cfg['model']['llm_mode'] == 'cache':
        # Cache geometry fit on training prompts only (leakage guard).
        base_cfg = apply_overrides(base_cfg, {'model': {
            'cache_norm_fit_hashes': list(bundle.train.prompt_hashes)}})
    set_seed(int(seed))
    ds = {k: v.copy() for k, v in bundle.datasets().items()}
    PromptControl(base_cfg).apply(ds, int(seed))
    cache_ov = []
    _prepare_tokens(base_cfg, entry['key'], ds, cache_ov)
    if cache_ov:
        if base_cfg['model']['llm_mode'] == 'none':
            base_cfg = apply_overrides(base_cfg, {'model': {
                'cache_npz_path': cache_ov[-1]}})
        else:
            base_cfg = apply_overrides(base_cfg, {'model': {
                'cache_npz_path': cache_ov[-1]}})
    label = entry['label']
    t0 = time.perf_counter()
    model = build_model_by_key(
        entry['key'], base_cfg, bundle.train.x_dim, bundle.train.site_dim,
        bundle.train.horizon_len, bundle.train.prompt_hashes,
        run_seed=int(seed))
    trainer = Trainer(base_cfg, model)
    log(f'START {label} seed={seed} '
        f'lr={base_cfg["training"]["learning_rate"]}'
        f' drop={base_cfg["model"]["dropout"]}'
        f' d_model={base_cfg["model"]["d_model"]}'
        f' norm={base_cfg["model"]["cache_norm"]}')
    hist = trainer.fit(ds['train'], ds['val'], f'{label}-s{seed}', int(seed))
    preds = trainer.predict(ds['test'])
    wall = time.perf_counter() - t0
    frame = flatten_predictions(ds['test'], preds, label, base_cfg)
    t_row = {
        'seed': int(seed), 'model': label,
        'wall_seconds': float(wall),
        'train_seconds': float(hist.get('fit_seconds', 0.0)),
        'predict_seconds': float(hist.get('predict_seconds', 0.0)),
        'peak_vram_gb': max(float(hist.get('fit_peak_vram_gb', 0.0)),
                            float(hist.get('predict_peak_vram_gb', 0.0))),
        'best_epoch': int(hist.get('best_epoch', -1)),
        'epochs_ran': int(len(hist.get('train_loss', []))),
        'learning_rate': float(hist.get('learning_rate', 0.0)),
        'weight_decay': float(hist.get('weight_decay', 0.0)),
        'best_val_loss': float(hist.get('best_val_loss', float('nan'))),
        'trainable_params': int(sum(p.numel() for p in model.parameters()
                                    if p.requires_grad)),
        'total_params': int(sum(p.numel() for p in model.parameters())),
        'n_train': int(len(ds['train'])), 'n_val': int(len(ds['val'])),
        'n_test': int(len(ds['test'])),
        'config_fp': _cfg_fp(base_cfg),
    }
    log(f'DONE {label} seed={seed} wall={wall:.1f}s '
        f'best_ep={t_row["best_epoch"]} epochs={t_row["epochs_ran"]} '
        f'peak_gb={t_row["peak_vram_gb"]:.2f} '
        f'val_loss={t_row["best_val_loss"]:.6f}')
    del trainer, model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return frame, t_row


def _cfg_fp(cfg: dict) -> str:
    from src.artifacts import config_fingerprint
    return config_fingerprint(cfg)


def _run_all(cfg: dict, run_dir: Path, exp_ids: list[int], log,
             resume: bool = False) -> dict:
    """Execute exp1-4 for the configured seeds into a new run_dir."""
    import pandas as pd
    run_dir = Path(run_dir)
    if resume:
        if not run_dir.is_dir():
            raise FileNotFoundError(f'resume dir missing: {run_dir}')
    else:
        if run_dir.exists():
            raise FileExistsError(f'run_dir already exists: {run_dir}')
        run_dir.mkdir(parents=True)
    seeds = [int(s) for s in cfg['training']['seeds']]
    plan = build_plan(cfg)
    bundle = build_data_bundle(cfg)
    summary = {'seeds': seeds, 'exps': exp_ids,
               'config_fp': _cfg_fp(cfg),
               'n_train': len(bundle.train), 'n_val': len(bundle.val),
               'n_test': len(bundle.test)}
    (run_dir / 'run_meta.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    # --- exp1/exp2/exp3 per seed, exp4 strata from exp1 ---
    all_ov, all_ci, all_co, all_tm = [], [], [], []
    all_lead, all_cs, all_strata4 = [], [], []
    for seed in seeds:
        seed_frames = {}
        for exp_id in [e for e in exp_ids if e in (1, 2, 3)]:
            spec = plan[exp_id]
            labels = [e['label'] for e in spec['entries']]
            frames, trows = {}, []
            for entry in spec['entries']:
                tag = f'exp{exp_id}_{entry["label"]}_s{seed}'
                pp = run_dir / f'{tag}_preds.parquet'
                mp = run_dir / f'{tag}_meta.json'
                done = None
                if resume and pp.is_file() and mp.is_file():
                    try:
                        old = json.loads(mp.read_text(encoding='utf-8'))
                        if 'timing' in old and old.get('seed') == seed:
                            done = old
                    except (OSError, ValueError):
                        done = None
                if done is not None:
                    fr = pd.read_parquet(pp)
                    tr = dict(done['timing'])
                    log(f'REUSE {entry["label"]} seed={seed}')
                else:
                    fr, tr = _run_one(cfg, entry, seed, bundle, log)
                    mp.write_text(json.dumps({
                        'tag': f'exp{exp_id}', 'label': entry['label'],
                        'seed': seed, 'overrides': entry['overrides'],
                        'config_fp': tr['config_fp'],
                        'rows': int(len(fr)),
                        'timing': tr,
                    }, ensure_ascii=False, indent=2), encoding='utf-8')
                fr.to_parquet(run_dir / f'{tag}_preds.parquet', index=False)
                frames[entry['label']] = fr
                trows.append(tr)
            mg = merge_model_predictions(frames, labels)
            if exp_id == 1:
                seed_frames['exp1'] = mg
            primary = ('ours' if exp_id == 1 else
                       'ours_full' if exp_id == 2 else 'route_cache')
            tables = compute_overall(mg, labels, cfg, primary=primary)
            for k, target in [('overall', all_ov), ('bootstrap_ci', all_ci),
                              ('contrasts', all_co)]:
                df = tables[k]
                if len(df):
                    df = df.copy()
                    df['seed'] = seed
                    target.append(df)
            tdf_e = pd.DataFrame(trows)
            tdf_e.to_csv(run_dir / f'exp{exp_id}_timing_s{seed}.csv',
                         index=False)
            for fn, key in [('metrics_overall', 'overall'),
                            ('contrasts', 'contrasts')]:
                df_e = tables[key].copy()
                if len(df_e):
                    df_e['seed'] = seed
                    df_e['exp'] = int(exp_id)
                    df_e.to_csv(
                        run_dir / f'exp{exp_id}_{fn}_s{seed}.csv',
                        index=False)
            if exp_id == 1 and spec.get('stratify', False):
                st = compute_strata(mg, labels, cfg)
                for k, target in [('by_lead_day', all_lead),
                                  ('by_cs_stratum', all_cs)]:
                    df = st[k].copy()
                    df['seed'] = seed
                    target.append(df)
            all_tm.extend(trows)
        # exp4: zero-training strata from exp1
        if 4 in exp_ids and 'exp1' in seed_frames:
            labels1 = [e['label'] for e in plan[1]['entries']]
            st = compute_strata(seed_frames['exp1'], labels1, cfg)
            for k, target in [('by_lead_day', all_strata4),
                              ('by_cs_stratum', all_strata4)]:
                df = st[k].copy()
                df['seed'] = seed
                target.append(df)
            seed_frames['exp4'] = seed_frames['exp1']
    if all_ov:
        pd.concat(all_ov, ignore_index=True).to_csv(
            run_dir / 'metrics_overall.csv', index=False)
    if all_ci:
        pd.concat(all_ci, ignore_index=True).to_csv(
            run_dir / 'bootstrap_ci.csv', index=False)
    if all_co:
        pd.concat(all_co, ignore_index=True).to_csv(
            run_dir / 'contrasts.csv', index=False)
    _ = None
    if all_tm:
        tdf = pd.DataFrame(all_tm)
        tdf.to_csv(run_dir / 'timing.csv', index=False)
        g = tdf.groupby('model')['train_seconds'].agg(['mean', 'std'])
        g.to_csv(run_dir / 'timing_summary.csv')
    if all_lead:
        pd.concat(all_lead, ignore_index=True).to_csv(
            run_dir / 'exp1_by_lead_day.csv', index=False)
    if all_cs:
        pd.concat(all_cs, ignore_index=True).to_csv(
            run_dir / 'exp1_by_cs_stratum.csv', index=False)
    if all_strata4:
        s4 = pd.concat(all_strata4, ignore_index=True)
        lead4 = s4[s4.get('lead_day').notna()] if 'lead_day' in s4 else s4
        cs4 = s4[s4.get('cs_stratum').notna()] if 'cs_stratum' in s4 else s4
        lead4.to_csv(run_dir / 'exp4_by_lead_day.csv', index=False)
        cs4.to_csv(run_dir / 'exp4_by_cs_stratum.csv', index=False)
    summary['done'] = True
    (run_dir / 'run_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main() -> int:
    """CLI entry: run exp1-4 for given seeds/protocol."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='exp', choices=['exp', 'list'])
    ap.add_argument('--protocol', default='per_station',
                    choices=['per_station', 'global_calendar'])
    ap.add_argument('--base-yaml', type=Path, default=_DEFAULT_BASE)
    ap.add_argument('--seeds', default='20261222')
    ap.add_argument('--exp', default='1,2,3,4')
    ap.add_argument('--run-dir', type=Path, default=None)
    ap.add_argument('--device', default=None)
    ap.add_argument('--resume', action='store_true',
                    help='reuse existing preds/meta in run-dir (same cfg fp)')
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]
    cfg = _load_v2_cfg(args.base_yaml, args.protocol, seeds[0], args.device)
    cfg = apply_overrides(cfg, {'training': {'seeds': seeds}})
    if args.mode == 'list':
        plan = build_plan(cfg)
        for k in sorted(plan):
            print(k, [e['label'] for e in plan[k]['entries']], flush=True)
        return 0
    if args.run_dir is None:
        print('--run-dir is required', flush=True)
        return 1
    ids = [int(x) for x in args.exp.split(',') if x.strip()]
    tag = f'{args.protocol}'
    if args.resume:
        summary = _run_all(cfg, args.run_dir, ids,
                           _seed_logger(seeds[0], tag), resume=True)
    else:
        summary = _run_all(cfg, args.run_dir, ids,
                           _seed_logger(seeds[0], tag))
    print('V2_RUN_DONE', json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
