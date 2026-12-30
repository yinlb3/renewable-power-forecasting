# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""Prompt diversity metrics for both protocols (per_station, global_calendar).

Metrics (all computed on the windows of one protocol configuration):
  unique windows/texts, exact template forms after digit masking,
  char-bigram Jaccard on unique texts (mean/median), token-length stats
  when a tokenizer is available (truncated share at max_text_tokens),
  embedding geometry of the route-A cache (pairwise cosine mean/std/min,
  effective rank via entropy of normalized eigenvalues, PC1 variance share),
  and a linear probe R2 of cached embeddings on window statistics.

Usage:
  python -X utf8 projects/llm_short_term_pv/prompt_diversity.py \
      --out projects/llm_short_term_pv/reports/extensions/prompt_diversity
"""

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

from src.backbones import load_cache_meta_vectors
from src.bundle import build_data_bundle
from src.config import apply_overrides, load_config
from src.utils import resolve_path

_P = Path(__file__).resolve().parent


def _strip_digits(t: str) -> str:
    return re.sub(r'[-+]?\d*\.?\d+', '#', t)


def _jaccard(a: str, b: str) -> float:
    ga = set(a[i:i + 2] for i in range(len(a) - 1))
    gb = set(b[i:i + 2] for i in range(len(b) - 1))
    return len(ga & gb) / max(len(ga | gb), 1)


def _geometry(vecs: np.ndarray) -> dict:
    v = np.asarray(vecs, dtype=np.float64)
    nrm = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    g = nrm @ nrm.T
    iu = np.triu_indices(g.shape[0], k=1)
    cos = g[iu]
    c = v - v.mean(axis=0, keepdims=True)
    cov = (c.T @ c) / max(c.shape[0] - 1, 1)
    ev = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    ev = ev[::-1]
    p = ev / max(ev.sum(), 1e-12)
    p = p[p > 0]
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    return {
        'n': int(v.shape[0]), 'dim': int(v.shape[1]),
        'cos_mean': float(cos.mean()), 'cos_std': float(cos.std()),
        'cos_min': float(cos.min()),
        'pc1_var_share': float(ev[0] / max(ev.sum(), 1e-12)),
        'effective_rank': eff_rank,
    }


def _probe_r2(vecs: np.ndarray, target: np.ndarray) -> float:
    """Train-only ridge linear probe R2 from embeddings to target."""
    x = np.asarray(vecs, dtype=np.float64)
    x1 = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    a = x1.T @ x1 + 1e-2 * np.eye(x1.shape[1])
    w = np.linalg.solve(a, x1.T @ np.asarray(target, dtype=np.float64))
    pred = x1 @ w
    ss = ((pred - target) ** 2).sum()
    st = ((target - target.mean()) ** 2).sum()
    return float(1.0 - ss / max(st, 1e-12))


def _analyse_protocol(name: str, cfg: dict, cache_path: str) -> dict:
    """Compute prompt diversity for one protocol configuration."""
    bundle = build_data_bundle(cfg)
    texts = []
    for ds in (bundle.train, bundle.val, bundle.test):
        texts.extend(ds.prompt_texts)
    hashes = []
    for ds in (bundle.train, bundle.val, bundle.test):
        hashes.extend(ds.prompt_hashes)
    uniq = sorted(set(texts))
    uni_hashes = sorted(set(hashes))
    forms = {_strip_digits(t) for t in uniq}
    samp = uniq if len(uniq) <= 600 else uniq[:600]
    vals = np.array([_jaccard(a, b) for a, b in itertools.combinations(
        samp, 2)])
    cp = str(resolve_path(cache_path))
    ch, cvecs, _ = load_cache_meta_vectors(cp, False)
    pos = {h: i for i, h in enumerate(ch)}
    sel = [pos[h] for h in uni_hashes if h in pos]
    missing = len(uni_hashes) - len(sel)
    geo = _geometry(cvecs[sel]) if sel else {}
    # Probe: cached embedding to regime rad-level (numeric prompt stat)
    rad = []
    for t in uniq:
        m = re.search('\u5e73\u5747\u6674\u7a7a\u6307\u6570([0-9.]+)', t)
        rad.append(float(m.group(1)) if m else np.nan)
    rad = np.asarray(rad)
    arr = np.array([pos.get(h, 0) for h in uni_hashes])
    r2 = ({'rad_level_r2': _probe_r2(cvecs[arr], rad)} if
          len(uni_hashes) == len(uniq) else {})
    tok_len = {}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            str(cfg['model']['model_name_or_path']), local_files_only=True)
        lens = [len(tok(t, add_special_tokens=False)['input_ids'])
                for t in uniq]
        max_tok = int(cfg['prompt']['max_text_tokens'])
        tok_len = {'tok_min': int(min(lens)), 'tok_max': int(max(lens)),
                   'tok_mean': float(np.mean(lens)),
                   'tok_truncated_share': float(np.mean(
                       [ln > max_tok for ln in lens]))}
    except Exception as exc:  # pragma: no cover - optional tokenizer
        tok_len = {'tokenizer_error': str(exc)[:120]}
    return {
        'protocol': name, 'n_windows': len(texts),
        'n_unique_texts': len(uniq), 'unique_ratio': len(uniq) / len(texts),
        'n_template_forms': len(forms),
        'char_bigram_jaccard_mean': float(vals.mean()) if len(vals) else 0,
        'char_bigram_jaccard_median': float(np.median(vals))
        if len(vals) else 0,
        'cache_path': cp, 'cache_missing_hashes': int(missing),
        'embedding_geometry': geo, 'probe': r2, 'tokens': tok_len,
        'n_train': len(bundle.train), 'n_val': len(bundle.val),
        'n_test': len(bundle.test),
    }


def main() -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(_P / 'config.yaml')
    cfg = apply_overrides(cfg, {'estimates': {'enabled': False},
                                'metrics': {'n_boot': 0}})
    cache_main = cfg['model']['cache_npz_path']
    cache_gc = ('projects/llm_short_term_pv/reports/cache/'
                'qwen35_2b_prompt_cache_gc_merged.npz')
    cache_rich = ('projects/llm_short_term_pv/reports/cache/'
                  'qwen35_2b_prompt_cache_rich.npz')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.append(_analyse_protocol('per_station', cfg, cache_main))
    c_gc = apply_overrides(cfg, {'split': {'mode': 'global_calendar'}})
    rows.append(_analyse_protocol('global_calendar', c_gc, cache_gc))
    c_rich = apply_overrides(cfg, {
        'prompt': {'kind': 'rich', 'max_text_tokens': 512},
        'model': {'cache_npz_path': cache_rich}})
    if Path(str(resolve_path(cache_rich))).is_file():
        rows.append(_analyse_protocol('per_station_rich', c_rich, cache_rich))
    (out / 'prompt_diversity.json').write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    for r in rows:
        print(json.dumps({k: r[k] for k in (
            'protocol', 'n_windows', 'n_unique_texts', 'n_template_forms',
            'char_bigram_jaccard_mean', 'cache_missing_hashes')},
            ensure_ascii=False), flush=True)
        print('  geometry', json.dumps(r['embedding_geometry']),
              'probe', json.dumps(r['probe']), flush=True)
    print('PROMPT_DIVERSITY_DONE', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
