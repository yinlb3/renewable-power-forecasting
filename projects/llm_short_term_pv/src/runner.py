# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-30
# @author yinlb
"""Experiment runner orchestrating models, seeds, core metrics and outputs."""

import copy
import gc
from pathlib import Path

import numpy as np
import torch

from .artifacts import ArtifactReuse
from .backbones import (
    build_lookup_indices, load_cache_meta_vectors, tokenize_prompts,
)
from .estimator import RunTimeEstimator
from .bundle import DataBundle, build_data_bundle
from .config import apply_overrides, save_json
from .experiments import build_plan
from .prompt_controls import PromptControl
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
        self._bundle_flag = bool(
            cfg['data'].get('include_history_power', False))

    def _bundle_for(self, cfg_arm: dict, base_bundle: DataBundle,
                    cache: dict) -> DataBundle:
        """Return a bundle matching the variant's history-power setting."""
        flag = bool(cfg_arm['data'].get('include_history_power', False))
        if flag == self._bundle_flag and self._bundle is not None:
            return base_bundle
        if flag in cache:
            return cache[flag]
        if self._bundle is not None:
            if not base_bundle.can_rebuild:
                raise RuntimeError(
                    'Injected bundle cannot switch include_history_power.')
            built = base_bundle.rebuild(cfg_arm)
        else:
            built = build_data_bundle(cfg_arm)
        cache[flag] = built
        return built

    def _resolve_cache_path(self, cfg_arm: dict, datasets: dict) -> str:
        """Return configured cache path or a fresh mock cache in demos."""
        path = str(cfg_arm['model']['cache_npz_path'])
        if not self._allow_toy:
            return path
        # Demo/toy runs always use a fresh mock cache so that a configured
        # real cache (whose prompt hashes match PVOD) cannot break demos.
        from .demo_data import write_mock_cache_npz
        all_h = []
        for ds in datasets.values():
            all_h.extend(ds.prompt_hashes)
        from .utils import fresh_tmp_dir
        p = write_mock_cache_npz(
            all_h, fresh_tmp_dir('llm_mock_cache_') / 'mock_cache.npz', 64)
        return str(p)

    def _prepare_bundle_tokens(self, cfg_arm: dict, key: str, datasets: dict
    ) -> None:
        if key != 'ours':
            return
        mode = cfg_arm['model']['llm_mode']
        m_cfg = cfg_arm['model']
        ref_cache = (mode == 'none'
                     and bool(m_cfg.get('no_llm_match_params', False))
                     and str(m_cfg.get('no_llm_ref_mode', 'cache'))
                     == 'cache')
        if mode == 'cache':
            path = self._resolve_cache_path(cfg_arm, datasets)
            self._cache_override_path = path
            allow_m = self._allow_toy or bool(m_cfg['allow_toy_backbone'])
            hashes, _, _ = load_cache_meta_vectors(path, allow_m)
            for ds in datasets.values():
                ds.set_prompt_lookup(build_lookup_indices(
                        hashes, ds.prompt_hashes))
        elif ref_cache:
            self._cache_override_path = self._resolve_cache_path(
                cfg_arm, datasets)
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
                    out_dir: Path, tag: str,
                    reuse: ArtifactReuse | None = None) -> tuple:
        base_cfg = apply_overrides(self._cfg, entry['overrides'])
        self._cache_override_path = ''
        if self._allow_toy and base_cfg['model'][
            'llm_mode'] in ('hf_frozen', 'hf_lora'):
            base_cfg = apply_overrides(base_cfg, {
                    'model': {'allow_toy_backbone': True}})
        key = entry['key']
        label = entry['label']
        if key == 'ours':
            mode = str(base_cfg['model']['llm_mode'])
            lrs = base_cfg['training']['learning_rates']
            if mode not in lrs:
                raise KeyError(
                    f'Missing training.learning_rates entry for {mode}')
            base_cfg = apply_overrides(base_cfg, {
                'training': {'learning_rate': float(lrs[mode])}})
        if reuse is not None:
            found = reuse.find(tag, label, int(seed))
            if found is not None:
                return found
        set_seed(int(seed))
        datasets = bundle.datasets()
        # Shallow copy references so token arrays can be set safely per model
        # without mutating shared lookup across differing cache files.
        ds_copies = {k: ds.copy() for k, ds in datasets.items()}
        PromptControl(base_cfg).apply(ds_copies, int(seed))
        self._prepare_bundle_tokens(base_cfg, key, ds_copies)
        if self._cache_override_path:
            base_cfg = apply_overrides(base_cfg, {'model': {
                        'cache_npz_path': self._cache_override_path}})
        model = build_model_by_key(
            key, base_cfg, bundle.train.x_dim, bundle.train.site_dim,
            bundle.train.horizon_len, bundle.train.prompt_hashes,
        )
        desc = f'{tag}-{label}-s{seed}'
        trainer = Trainer(base_cfg, model)
        hist = trainer.fit(ds_copies['train'], ds_copies[
                'val'], desc, int(seed))
        preds = trainer.predict(ds_copies['test'])
        hist.update(trainer.stats)
        hist['epochs_ran'] = len(hist.get('train_loss', []))
        hist['n_train_samples'] = len(ds_copies['train'])
        hist['n_test_samples'] = len(ds_copies['test'])
        hist['trainable_params'] = int(sum(
            p.numel() for p in model.parameters() if p.requires_grad))
        hist['total_params'] = int(sum(p.numel() for p in model.parameters()))
        frame = flatten_predictions(ds_copies['test'
            ], preds, label, base_cfg)
        if reuse is not None:
            reuse.save(tag, label, int(seed), frame, hist)
        else:
            pred_file = out_dir / f'{tag}_{label}_s{seed}_preds.parquet'
            # Save compact MW predictions on unique keys for later inspection.
            keep_cols = [
                'station', 'day', 'slot', 'y', 'cap_mw', 'lead_day', label]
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
        reuse = ArtifactReuse(self._cfg, out_dir)
        bundle_cache = {}

        for exp_id in sorted(int(e) for e in exp_ids):
            spec = plan[exp_id]
            if exp_id == 4:
                models = list(self._cfg['experiments']['exp1']['models'])
                e1_labels = [e['label'] for e in plan[1]['entries']]
                if not exp1_merged_by_seed:
                    for sd in use_seeds:
                        frames = {}
                        for lb in e1_labels:
                            found = reuse.find('exp1', lb, int(sd))
                            if found is not None:
                                frames[lb] = found[0]
                        if len(frames) == len(e1_labels):
                            exp1_merged_by_seed[int(sd)] = (
                                merge_model_predictions(frames, e1_labels))
                if not exp1_merged_by_seed:
                    raise ValueError(
                        'Exp4 needs exp1 predictions; run --exp 1,4 or set '
                        'experiments.artifacts.source_dirs to an exp1 run.')
                e1_primary = next(
                    (x for x in e1_labels if x.startswith('ours')),
                    e1_labels[0])
                parts = {k: [] for k in (
                    'lead', 'cs', 'lead_ci', 'lead_co', 'cs_ci', 'cs_co')}
                for sd, mg in exp1_merged_by_seed.items():
                    st = compute_strata(mg, models, self._cfg,
                                        primary=e1_primary)
                    for k, src in (
                            ('lead', 'by_lead_day'),
                            ('cs', 'by_cs_stratum'),
                            ('lead_ci', 'by_lead_day_ci'),
                            ('lead_co', 'by_lead_day_contrasts'),
                            ('cs_ci', 'by_cs_stratum_ci'),
                            ('cs_co', 'by_cs_stratum_contrasts')):
                        if src in st and len(st[src]):
                            df = st[src].copy()
                            df['seed'] = sd
                            parts[k].append(df)
                fsmap = {
                    'lead': 'exp4_by_lead_day.csv',
                    'cs': 'exp4_by_cs_stratum.csv',
                    'lead_ci': 'exp4_by_lead_day_ci.csv',
                    'lead_co': 'exp4_by_lead_day_contrasts.csv',
                    'cs_ci': 'exp4_by_cs_stratum_ci.csv',
                    'cs_co': 'exp4_by_cs_stratum_contrasts.csv',
                }
                import pandas as pd
                files = []
                for k, fname in fsmap.items():
                    if parts[k]:
                        pd.concat(parts[k], ignore_index=True).to_csv(
                            out_dir / fname, index=False)
                        files.append(fname)
                summary['exp4'] = {'files': files}
                continue

            labels = [e['label'] for e in spec['entries']]
            primary = _PRIMARY_FOR_EXP.get(exp_id)
            if primary not in labels:
                ours_l = [x for x in labels if x.startswith('ours')]
                primary = ours_l[0] if ours_l else (
                    labels[0] if labels else '')
            ov_rows, ci_rows, co_rows, dm_rows = [], [], [], []
            lead_rows, cs_rows, time_rows = [], [], []
            lead_ci_rows, lead_co_rows = [], []
            cs_ci_rows, cs_co_rows = [], []
            import pandas as pd
            for sd in use_seeds:
                frames = {}
                for entry in spec['entries']:
                    cfg_arm = apply_overrides(self._cfg, entry['overrides'])
                    arm_bundle = self._bundle_for(
                        cfg_arm, bundle, bundle_cache)
                    fr, hist = self._run_single(entry, int(sd),
                        arm_bundle, out_dir, f'exp{exp_id}', reuse=reuse)
                    frames[entry['label']] = fr
                    time_rows.append({
                        'seed': int(sd), 'model': entry['label'],
                        'train_seconds': hist.get('fit_seconds', 0.0),
                        'predict_seconds': hist.get('predict_seconds', 0.0),
                        'peak_vram_gb': max(
                            float(hist.get('fit_peak_vram_gb', 0.0)),
                            float(hist.get('predict_peak_vram_gb', 0.0))),
                        'best_epoch': hist.get('best_epoch', -1),
                        'epochs_ran': hist.get('epochs_ran', 0),
                        'n_train_samples': hist.get('n_train_samples', 0),
                        'n_test_samples': hist.get('n_test_samples', 0),
                        'reused': bool(hist.get('reused', False)),
                        'trainable_params': hist.get('trainable_params', 0),
                        'total_params': hist.get('total_params', 0),
                    })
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
                    st = compute_strata(mg, labels, self._cfg,
                                        primary=primary)
                    for k, target in [
                            ('by_lead_day', lead_rows),
                            ('by_cs_stratum', cs_rows),
                            ('by_lead_day_ci', lead_ci_rows),
                            ('by_lead_day_contrasts', lead_co_rows),
                            ('by_cs_stratum_ci', cs_ci_rows),
                            ('by_cs_stratum_contrasts', cs_co_rows)]:
                        if k in st and len(st[k]):
                            df = st[k].copy()
                            df['seed'] = int(sd)
                            target.append(df)
            for fname, rows in [
                ('metrics_overall.csv', ov_rows), ('bootstrap_ci.csv', ci_rows),
                ('contrasts.csv', co_rows), ('dm.csv', dm_rows),
                ('by_lead_day.csv', lead_rows), ('by_cs_stratum.csv', cs_rows),
                ('by_lead_day_ci.csv', lead_ci_rows),
                ('by_lead_day_contrasts.csv', lead_co_rows),
                ('by_cs_stratum_ci.csv', cs_ci_rows),
                ('by_cs_stratum_contrasts.csv', cs_co_rows),
            ]:
                if rows:
                    pd.concat(rows, ignore_index=True).to_csv(
                        out_dir / f'exp{exp_id}_{fname}', index=False)
            if time_rows:
                tdf = pd.DataFrame(time_rows)
                tdf.to_csv(out_dir / f'exp{exp_id}_timing.csv', index=False)
            if ov_rows:
                odf = pd.concat(ov_rows, ignore_index=True)
                num = [c for c in odf.select_dtypes('number').columns
                       if c not in ('seed',)]
                if num:
                    agg = odf.groupby('model')[num].agg(['mean', 'std'])
                    agg.columns = [f'{a}_{b}' for a, b in agg.columns]
                    agg.reset_index().to_csv(
                        out_dir / f'exp{exp_id}_metrics_summary.csv',
                        index=False)
                if exp_id == 3:
                    sdf = odf.groupby('model')[num].mean().reset_index()
                    if time_rows:
                        g = pd.DataFrame(time_rows).groupby('model').mean(
                            numeric_only=True).reset_index()
                        sdf = sdf.merge(g, on='model', how='left')
                    sdf.to_csv(out_dir / 'exp3_summary.csv', index=False)
            summary[f'exp{exp_id}'] = {'title': spec['title'
                ], 'models': labels, 'seeds': [int(s) for s in use_seeds]}
        save_json(out_dir / 'run_summary.json', {'summary': summary})
        estimator = RunTimeEstimator(self._cfg)
        if estimator.enabled:
            est = estimator.estimate(out_dir)
            if est:
                estimator.write(est, Path(out_dir).name)
                summary['estimates'] = est
        return summary

    def copy(self) -> 'ExperimentRunner':
        """Return a runner sharing bundle with a fresh config copy."""
        return ExperimentRunner(self._cfg, self._bundle, self._allow_toy)
