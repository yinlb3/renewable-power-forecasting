# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""Five-seed statistics: mean prediction, day-block bootstrap, Holm/BH.

For each experiment (1/2/3) and each protocol, loads the per-seed prediction
parquets from run directories:

  <runs_root>/<run_prefix>_s<seed>/exp{1,2,3}_<label>_s<seed>_preds.parquet

Model prediction = mean over seeds of the per-seed MW predictions (seeds
are training repetitions on the same test set, not independent samples).
The inferential unit is the calendar day block: one paired day-block
bootstrap (2,000 resamples, seed 20261222) gives percentile CIs for each
model nRMSE and for all pairwise contrasts (model - base).
Multiplicity: Holm (FWER) and Benjamini-Hochberg (FDR) adjusted p-values.
Bootstrap p is the two-sided sign-flip proportion: 2 * min(P(diff<=0),
P(diff>=0)), clipped to [0, 1]; "significant" uses the CI excluding 0.

Usage:
  python -X utf8 projects/llm_short_term_pv/stats_v2.py \
      --runs-root projects/llm_short_term_pv/reports/runs \
      --run-prefix v2_main \
      --out projects/llm_short_term_pv/reports/stats/v2_main
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import apply_overrides, load_config
from src.metrics_eval import compute_overall, merge_model_predictions
from src.utils import load_core_file

_EXP_LABELS = {
    1: ['patchtst', 'cross_var', 'time_llm', 'ours_nwp', 'ours_hist'],
    2: ['ours_full', 'ablation_static_prompt', 'ablation_no_site',
        'ablation_no_llm', 'ablation_concat_fusion',
        'ablation_shuffled_prompt'],
    3: ['route_cache', 'route_hf_frozen', 'route_hf_lora',
        'random_features_a', 'random_backbone_b', 'random_backbone_c'],
}
_PRIMARY = {1: 'ours_nwp', 2: 'ours_full', 3: 'route_cache'}


def _load_seed_frames(runs_root: Path, run_prefix: str, seeds: list[int],
                     exp_id: int, labels: list[str]) -> dict:
    """Return {label: {seed: pred_frame}} from per-seed run directories."""
    out = {}
    for lab in labels:
        out[lab] = {}
        for sd in seeds:
            p = (runs_root / f'{run_prefix}_s{sd}' /
                 f'exp{exp_id}_{lab}_s{sd}_preds.parquet')
            if p.is_file():
                out[lab][sd] = pd.read_parquet(p)
    return out


def _mean_pred_frame(per_label: dict, labels: list[str]) -> tuple:
    """Average MW predictions over seeds present for every label."""
    seeds = None
    for lab in labels:
        s = set(per_label[lab].keys())
        seeds = s if seeds is None else (seeds & s)
    seeds = sorted(seeds or [])
    if not seeds:
        return None, []
    frames = {}
    for lab in labels:
        parts = [per_label[lab][sd] for sd in seeds]
        base = parts[0][['station', 'day', 'slot', 'y', 'cap_mw', 'cs_index',
                         'lead_day']].copy()
        base = base.sort_values(['station', 'day', 'slot']).reset_index(
            drop=True)
        vals = []
        for fr in parts:
            sub = fr.sort_values(['station', 'day', 'slot'])
            if len(sub) != len(base):
                raise ValueError(f'row count mismatch for {lab}')
            vals.append(sub[lab].to_numpy('float64'))
        base[lab] = np.mean(np.stack(vals, axis=0), axis=0)
        frames[lab] = base
    return merge_model_predictions(frames, labels), seeds


def _adjust_pvalues(pvals: dict[str, float]) -> dict[str, dict]:
    """Holm and Benjamini-Hochberg adjusted p-values for a family."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    holm, bh = {}, {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        holm[k] = running
    prev = 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        val = min(prev, min(1.0, m * p / (i + 1)))
        bh[k] = val
        prev = val
    return {k: {'p_raw': float(pvals[k]), 'p_holm': float(holm[k]),
                'p_bh': float(bh[k])} for k in pvals}


def _boot_contrast(merged: pd.DataFrame, cfg: dict, base: str,
                   labels: list[str]) -> pd.DataFrame:
    """Day-block bootstrap contrasts using shared core bootstrap."""
    cb = load_core_file('bootstrap.py', 'core_bootstrap_stats')
    n_boot = int(cfg['metrics']['n_boot'])
    _, con = cb.paired_bootstrap(
        merged, n_boot, int(cfg['metrics']['boot_seed']), labels,
        bases=[base], include_rel=True)
    return con


def _summarize_protocol(runs_root: Path, run_prefix: str, seeds: list[int],
                       cfg: dict) -> tuple:
    """Return (metrics_table, contrast_table) for one protocol."""
    m_rows, c_rows = [], []
    for exp_id, labels in _EXP_LABELS.items():
        per = _load_seed_frames(runs_root, run_prefix, seeds, exp_id, labels)
        present = [lab for lab in labels if per[lab]]
        if not present:
            continue
        merged, used = _mean_pred_frame(per, present)
        primary = _PRIMARY[exp_id]
        if primary not in present:
            primary = present[0]
        tables = compute_overall(merged, present, cfg, primary=primary)
        ov = tables['overall'].copy()
        ov['seed_mean_n'] = len(used)
        ov['nrmse_seeds_mean'] = [float(np.mean([float(np.sqrt(np.mean(
            ((per[m][sd]['y'] - per[m][sd][m]) /
              per[m][sd]['cap_mw']) ** 2)) * 100.0) for sd in used]))
            for m in ov['model']]
        ov['seeds_used'] = ','.join(str(s) for s in used)
        m_rows.append(ov)
        con = _boot_contrast(merged, cfg, primary, present)
        pvals = {f'{r.contrast}': float(
            2 * min(r.prob_better, 1 - r.prob_better)) for r in
            con.itertuples()}
        adj = _adjust_pvalues(pvals)
        con['p_raw'] = [adj[k]['p_raw'] for k in con['contrast']]
        con['p_holm'] = [adj[k]['p_holm'] for k in con['contrast']]
        con['p_bh'] = [adj[k]['p_bh'] for k in con['contrast']]
        con['sig_ci95'] = (con['ci_low_pp'] * con['ci_high_pp']) > 0
        c_rows.append(con)
    m_df = (pd.concat(m_rows, ignore_index=True) if m_rows
            else pd.DataFrame())
    c_df = (pd.concat(c_rows, ignore_index=True) if c_rows
            else pd.DataFrame())
    return m_df, c_df


def main() -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-root', type=Path, required=True)
    ap.add_argument('--run-prefix', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seeds', default='20261222,261230,27,823,9102')
    ap.add_argument('--protocol', default='per_station')
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]
    cfg = load_config(Path(__file__).resolve().parent / 'config.yaml')
    cfg = apply_overrides(cfg, {'metrics': {'n_boot': 2000}})
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    m_df, c_df = _summarize_protocol(args.runs_root, args.run_prefix, seeds,
                                    cfg)
    m_df.to_csv(out / 'metrics_meanpred.csv', index=False)
    c_df.to_csv(out / 'contrasts_meanpred.csv', index=False)
    info = {'run_prefix': args.run_prefix, 'seeds': seeds,
            'protocol': args.protocol, 'n_boot': 2000,
            'boot_seed': int(cfg['metrics']['boot_seed']),
            'n_models': int(len(m_df)), 'n_contrasts': int(len(c_df))}
    (out / 'stats_meta.json').write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print('STATS_DONE', json.dumps(info, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
