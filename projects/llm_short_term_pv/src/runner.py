# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Experiment runner orchestrating models, seeds, core metrics and outputs."""

import copy
import gc
from pathlib import Path

import numpy as np
import torch

from .backbones import (
    build_lookup_indices, load_cache_meta_vectors, tokenize_prompts,
)
from .bundle import DataBundle, build_data_bundle
from .config import apply_overrides, save_json
from .experiments import build_plan
from .metrics_eval import (
    compute_overall, compute_strata,
    flatten_predictions, merge_model_predictions,
)
from .registry import build_model_by_key
from .trainer import Trainer
from .utils import ensure_new_dir, set_seed

_PRIMARY_FOR_EXP = {1: 'ours', 2: 'ours_full', 3: None}


def _toy_tokens(texts: list[str], vocab: int, max_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic synthetic token IDs for ToyBackbone demos."""
    ids = np.zeros((len(texts), int(max_len)), dtype=np.int64)
    mask = np.zeros((len(texts), int(max_len)), dtype=np.int64)
    span = min(int(max_len), 24)
    import hashlib
    for i, t in enumerate(texts):
        seed = int(hashlib.sha256(t.encode('utf-8')).hexdigest()[:12], 16)
        rng = np.random.default_rng(seed)
        seq = rng.integers(1, max(int(vocab) - 1, 2), size=span)
        ids[i, :span] = seq
        mask[i, :span] = 1
    return ids, mask


class ExperimentRunner:
    """Run experiments on a real (loaded) or injected DataBundle."""

    def __init__(self, cfg: dict, bundle: DataBundle | None = None,
                 allow_demo_toy: bool = False) -> None:
        self._cfg = copy.deepcopy(cfg)
        self._bundle = bundle
        self._allow_toy = bool(allow_demo_toy)

    def _prepare_bundle_tokens(self, cfg_arm: dict, key: str, datasets: dict
    ) -> None:
        if key != 'ours':
            return
        mode = cfg_arm['model']['llm_mode']
        if mode == 'cache':
            path = str(cfg_arm['model']['cache_npz_path'])
            allow_m = self._allow_toy or bool(
                cfg_arm['model']['allow_toy_backbone'])
            if self._allow_toy and (not path or not Path(path).is_file()):
                from .demo_data import write_mock_cache_npz
                all_h = []
                for ds in datasets.values():
                    all_h.extend(ds.prompt_hashes)
                from .utils import fresh_tmp_dir
                p = write_mock_cache_npz(
                    all_h, fresh_tmp_dir('llm_mock_cache_'
                    ) / 'mock_cache.npz', 64
                )
                path = str(p)
                self._cache_override_path = path
            else:
                self._cache_override_path = path
            hashes, _, _ = load_cache_meta_vectors(path, allow_m)
            for ds in datasets.values():
                ds.set_prompt_lookup(build_lookup_indices(
                        hashes, ds.prompt_hashes))
        elif mode in ('hf_frozen', 'hf_lora'):
            use_toy = self._allow_toy or bool(
                cfg_arm['model']['allow_toy_backbone'])
            if use_toy:
                vocab = int(cfg_arm['model']['toy_vocab_size'])
                mlen = int(cfg_arm['prompt']['max_text_tokens'])
                for ds in datasets.values():
                    ids, m = _toy_tokens(ds.prompt_texts, vocab, mlen)
                    ds.set_prompt_tensors(ids, m)
            else:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(
                    str(cfg_arm['model'][
                            'model_name_or_path']), local_files_only=True,
                )
                mlen = int(cfg_arm['prompt']['max_text_tokens'])
                for ds in datasets.values():
                    ids, m = tokenize_prompts(ds.prompt_texts, tok, mlen)
                    ds.set_prompt_tensors(ids, m)

    def _run_single(self, entry: dict, seed: int, bundle: DataBundle,
                    out_dir: Path, tag: str) -> tuple:
        base_cfg = apply_overrides(self._cfg, entry['overrides'])
        self._cache_override_path = ''
        if self._allow_toy and base_cfg['model'][
            'llm_mode'] in ('hf_frozen', 'hf_lora'):
            base_cfg = apply_overrides(base_cfg, {
                    'model': {'allow_toy_backbone': True}})
        key = entry['key']
        set_seed(int(seed))
        datasets = bundle.datasets()
        # Shallow copy references so token arrays can be set safely per model
        # without mutating shared lookup across differing cache files.
        ds_copies = {k: ds.copy() for k, ds in datasets.items()}
        self._prepare_bundle_tokens(base_cfg, key, ds_copies)
        if self._cache_override_path:
            base_cfg = apply_overrides(base_cfg, {'model': {
                        'cache_npz_path': self._cache_override_path}})
        model = build_model_by_key(
            key, base_cfg, bundle.train.x_dim, bundle.train.site_dim,
            bundle.train.horizon_len, bundle.train.prompt_hashes,
        )
        desc = f'{tag}-{entry["label"]}-s{seed}'
        trainer = Trainer(base_cfg, model)
        hist = trainer.fit(ds_copies['train'], ds_copies[
                'val'], desc, int(seed))
        preds = trainer.predict(ds_copies['test'])
        frame = flatten_predictions(ds_copies['test'
            ], preds, entry['label'], base_cfg)
        pred_file = out_dir / f'{tag}_{entry["label"]}_s{seed}_preds.parquet'
        # Save compact MW predictions on unique keys for later inspection.
        keep_cols = [
            'station', 'day', 'slot', 'y', 'cap_mw', 'lead_day', entry['label']]
        frame[keep_cols].to_parquet(pred_file, index=False)
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return frame, hist

    def run(self, exp_ids: list[int], run_dir: Path,
            seeds: list[int] | None = None) -> dict:
        """Execute selected experiments into a brand-new run_dir."""
        out_dir = ensure_new_dir(Path(run_dir))
        plan = build_plan(self._cfg)
        for e in exp_ids:
            if int(e) not in plan:
                raise ValueError(f'Unknown experiment id {e}; choices {
                        sorted(plan.keys())}')
        bundle = (
            self._bundle if self._bundle is not None
            else build_data_bundle(self._cfg)
        )
        use_seeds = list(seeds) if seeds else list(
            self._cfg['training']['seeds'])
        summary = {}
        exp1_merged_by_seed = {}

        for exp_id in sorted(int(e) for e in exp_ids):
            spec = plan[exp_id]
            if exp_id == 4:
                if not exp1_merged_by_seed:
                    raise ValueError('Exp4 needs exp1; run --exp 1,4 or all.')
                models = list(self._cfg['experiments']['exp1']['models'])
                lead_parts, cs_parts = [], []
                for sd, mg in exp1_merged_by_seed.items():
                    st = compute_strata(mg, models, self._cfg)
                    l_df = st['by_lead_day']
                    l_df['seed'] = sd
                    c_df = st['by_cs_stratum']
                    c_df['seed'] = sd
                    lead_parts.append(l_df)
                    cs_parts.append(c_df)
                import pandas as pd
                pd.concat(lead_parts, ignore_index=True
                ).to_csv(out_dir / 'exp4_by_lead_day.csv', index=False)
                pd.concat(cs_parts, ignore_index=True
                ).to_csv(out_dir / 'exp4_by_cs_stratum.csv', index=False)
                summary['exp4'] = {
                    'files': ['exp4_by_lead_day.csv', 'exp4_by_cs_stratum.csv']}
                continue

            labels = [e['label'] for e in spec['entries']]
            primary = _PRIMARY_FOR_EXP.get(exp_id) or (
                labels[0] if labels else '')
            ov_rows, ci_rows, co_rows, dm_rows = [], [], [], []
            lead_rows, cs_rows = [], []
            import pandas as pd
            for sd in use_seeds:
                frames = {}
                for entry in spec['entries']:
                    fr, hist = self._run_single(entry, int(sd
                        ), bundle, out_dir, f'exp{exp_id}')
                    frames[entry['label']] = fr
                mg = merge_model_predictions(frames, labels)
                if exp_id == 1:
                    exp1_merged_by_seed[int(sd)] = mg
                tables = compute_overall(mg, labels, self._cfg, primary=primary)
                for k, target in [('overall', ov_rows), ('bootstrap_ci', ci_rows
                    ), ('contrasts', co_rows), ('dm', dm_rows)]:
                    df = tables[k]
                    if len(df):
                        df = df.copy()
                        df['seed'] = int(sd)
                        target.append(df)
                if spec.get('stratify', False):
                    st = compute_strata(mg, labels, self._cfg)
                    for k, target in [('by_lead_day', lead_rows
                        ), ('by_cs_stratum', cs_rows)]:
                        df = st[k].copy()
                        df['seed'] = int(sd)
                        target.append(df)
            for fname, rows in [
                ('metrics_overall.csv', ov_rows), ('bootstrap_ci.csv', ci_rows),
                ('contrasts.csv', co_rows), ('dm.csv', dm_rows),
                ('by_lead_day.csv', lead_rows), ('by_cs_stratum.csv', cs_rows),
            ]:
                if rows:
                    pd.concat(rows, ignore_index=True).to_csv(
                        out_dir / f'exp{exp_id}_{fname}', index=False)
            summary[f'exp{exp_id}'] = {'title': spec['title'
                ], 'models': labels, 'seeds': [int(s) for s in use_seeds]}
        save_json(out_dir / 'run_summary.json', {'summary': summary})
        return summary

    def copy(self) -> 'ExperimentRunner':
        """Return a runner sharing bundle with a fresh config copy."""
        return ExperimentRunner(self._cfg, self._bundle, self._allow_toy)
