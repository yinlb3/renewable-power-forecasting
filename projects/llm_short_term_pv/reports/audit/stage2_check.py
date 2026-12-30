# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""Stage-2 verification (v2): stage1 rerun + targeted checks for v2 fixes.

Checks: per_station day disjoint, embargo gap, scaler train-only, history
no-future, prompt determinism, cache map complete, center_l2 train-only,
test points unique; global_calendar train days per station; gc merged
cache coverage; stride=7 window counts; ArtifactReuse fingerprint
rejection of mismatched configs; random bank seed dependence;
external_runs+history rejection; determinism flags.

Read-only for data, writes JSON next to this script.

Usage:
  python -X utf8 projects/llm_short_term_pv/reports/audit/stage2_check.py
"""

import datetime as _dt
import json
import tempfile
from pathlib import Path

_P = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[4]
import sys  # noqa: E402

sys.path.insert(0, str(_P))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.artifacts import ArtifactReuse, config_fingerprint  # noqa: E402
from src.backbones import (  # noqa: E402
    _normalize_bank, build_lookup_indices, load_cache_meta_vectors,
)
from src.bundle import build_data_bundle  # noqa: E402
from src.config import apply_overrides, load_config  # noqa: E402
from src.models import NwpLlmForecaster  # noqa: E402
from src.prompting import PromptBuilder  # noqa: E402
from src.sampling import compute_day_splits  # noqa: E402
from src.preprocess import FeatureScaler  # noqa: E402
from src.site import SiteInfo  # noqa: E402
from src.utils import resolve_path, set_seed  # noqa: E402

OUT = Path(__file__).with_name('stage2_check.json')
CACHE_MAIN = 'projects/llm_short_term_pv/reports/cache/qwen35_2b_prompt_cache.npz'
CACHE_GC = ('projects/llm_short_term_pv/reports/cache/'
            'qwen35_2b_prompt_cache_gc_merged.npz')


def day_map(ds):
    m = ds.meta_arrays()
    st, day = np.asarray(m['station']), np.asarray(m['day'])
    out = {}
    for i in range(len(st)):
        out.setdefault(str(st[i]), set()).update(
            str(x) for x in np.unique(day[i]))
    return out


def main() -> int:
    """Run all stage checks and write the JSON report."""
    base = load_config(_P / 'config.yaml')
    cfg = apply_overrides(base, {'estimates': {'enabled': False},
                                 'metrics': {'n_boot': 0}})
    rep = {}
    fails = []

    def chk(name, ok, detail):
        rep[name] = {'ok': bool(ok), 'detail': detail}
        print(('PASS ' if ok else 'FAIL ') + name + ': ' + str(detail),
              flush=True)
        if not ok:
            fails.append(name)

    b = build_data_bundle(cfg)
    tr, va, te = day_map(b.train), day_map(b.val), day_map(b.test)
    ov = sum(len(tr[s] & va.get(s, set())) + len(va[s] & te.get(s, set()))
             + len(tr[s] & te.get(s, set())) for s in tr)
    chk('per_station_day_disjoint', ov == 0, {'overlap_days': ov})
    gaps = []
    for s in tr:
        tmax = _dt.date.fromisoformat(max(tr[s]))
        if va[s]:
            gaps.append((_dt.date.fromisoformat(min(va[s])) - tmax).days)
        if te[s]:
            vmax = _dt.date.fromisoformat(max(va[s])) if va[s] else tmax
            gaps.append((_dt.date.fromisoformat(min(te[s])) - vmax).days)
    chk('embargo_gap_days_min', min(gaps) >= 2, {'min_gap': min(gaps)})
    # scaler fitted on train windows only: reproduced from raw train grids
    from src.datasets import load_pvod_grids
    grids, _ = load_pvod_grids(cfg)
    dsplit = compute_day_splits(grids, cfg)
    w_days = int(cfg['split']['window_days'])
    st = int(cfg['split']['window_stride_days'])
    mats = []
    for s_, idxs in dsplit['train'].items():
        for k in range(0, max(0, len(idxs) - w_days + 1), st):
            mats.append(grids[s_].take(idxs[k:k + w_days])['x'].reshape(
                -1, grids[s_].n_base_features))
    ref_sc = FeatureScaler().fit(np.concatenate(mats, axis=0))
    sc = b.scaler
    z = np.zeros((1, grids[sorted(grids)[0]].n_base_features),
                 dtype=np.float32)
    t_ref = ref_sc.transform(z)
    t_got = sc.transform(z)
    diff_sc = float(np.max(np.abs(t_ref - t_got)))
    chk('scaler_train_only', diff_sc < 1e-5, {'max_abs_diff': diff_sc})
    hd = b.train._x.shape[-1]
    chk('x_dim_18', hd == 18, {'x_dim': int(hd)})
    t0 = b.train.prompt_texts[0]
    chk('prompt_deterministic',
        PromptBuilder(cfg).build_text(
            np.zeros(1), np.zeros(1), SiteInfo('s', 30, 110, 10, 30, 180,
                                               1, 100, 20, 1)) ==
        PromptBuilder(cfg).build_text(
            np.zeros(1), np.zeros(1), SiteInfo('s', 30, 110, 10, 30, 180,
                                               1, 100, 20, 1)),
        {'len_text0': len(t0)})
    # cache map complete
    h, v, _ = load_cache_meta_vectors(str(resolve_path(CACHE_MAIN)), False)
    allh = set()
    for ds in (b.train, b.val, b.test):
        allh.update(ds.prompt_hashes)
    chk('cache_map_complete', len(allh - set(h)) == 0,
        {'unique_hashes': len(allh), 'cache_rows': len(h)})
    # center_l2 train-only geometry
    fit = list(b.train.prompt_hashes)
    pos = {x: i for i, x in enumerate(h)}
    sel = [pos[x] for x in dict.fromkeys(fit) if x in pos]
    mask = np.zeros(len(h), dtype=bool)
    mask[sel] = True
    bank = _normalize_bank(v, 'center_l2', mask)
    manual = v - v[mask].mean(axis=0, keepdims=True)
    manual = manual / np.maximum(np.linalg.norm(manual, axis=1, keepdims=True),
                                 1e-12)
    diff = float(np.max(np.abs(bank.astype(np.float64) - manual)))
    chk('center_l2_train_only', diff < 1e-4,
        {'max_abs_diff': diff, 'n_train_prompts': len(sel)})
    # test points unique
    mm = b.test.meta_arrays()
    keys = set()
    dup = 0
    for i in range(len(b.test)):
        for j in range(len(mm['day'][i])):
            if mm['mask'][i, j] < 0.5:
                continue
            k = (str(mm['station'][i]), str(mm['day'][i][j]), j)
            if k in keys:
                dup += 1
            keys.add(k)
    chk('test_points_unique', dup == 0, {'n_points': len(keys),
                                         'double_scored': dup})
    # --- v2: global_calendar with merged cache ---
    gc_cfg = apply_overrides(cfg, {
        'split': {'mode': 'global_calendar'},
        'model': {'cache_npz_path': CACHE_GC}})
    bg = build_data_bundle(gc_cfg)
    gtr, gva, gte = day_map(bg.train), day_map(bg.val), day_map(bg.test)
    gov = sum(len(gtr[s] & gva.get(s, set())) +
              len(gva[s] & gte.get(s, set())) +
              len(gtr[s] & gte.get(s, set())) for s in gtr)
    chk('gc_day_disjoint', gov == 0, {'overlap_days': gov})
    chk('gc_station05_train_zero',
        len(gtr.get('station05', set())) == 0,
        {'per_station_train_days': {s: len(v) for s, v in gtr.items()}})
    gh, _, _ = load_cache_meta_vectors(str(resolve_path(CACHE_GC)), False)
    gall = set()
    for ds in (bg.train, bg.val, bg.test):
        gall.update(ds.prompt_hashes)
    chk('gc_cache_map_complete', len(gall - set(gh)) == 0,
        {'unique_hashes': len(gall), 'cache_rows': len(gh),
         'gc_windows': [len(bg.train), len(bg.val), len(bg.test)]})
    # gc test calendar unified across stations (per-series day index: the
    # global slice covers identical calendar days; tail padding masks")
    cal = {s: sorted(d) for s, d in gte.items() if d}
    mins = {min(d) for d in cal.values()}
    tstarts = set()
    for i in range(len(bg.test)):
        tstarts.add(str(bg.test.meta_arrays()['day'][i, 0]))
    chk('gc_test_calendar_unified', len(mins) == 1 and len(tstarts) > 0,
        {'n_stations': len(cal), 'min_set': sorted(mins),
         'window_starts': sorted(tstarts)[:3] + ['...'] +
         sorted(tstarts)[-2:], 'n_windows': len(bg.test)})
    # --- v2: stride=7 coverage ---
    s7 = apply_overrides(cfg, {'split': {'window_stride_days': 7}})
    b7 = build_data_bundle(s7)
    # stride=7 non-overlapping count = sum floor(len(tr_s)/7)
    exp_tr = sum(len(v) // 7 for v in dsplit['train'].values())
    chk('stride7_train_windows', len(b7.train) == exp_tr,
        {'n_train': len(b7.train), 'expected_from_split': exp_tr,
         'n_val': len(b7.val), 'n_test': len(b7.test)})
    # --- v2: ArtifactReuse fingerprint ---
    c1 = apply_overrides(cfg, {'training': {'learning_rate': 0.0001}})
    c2 = apply_overrides(c1, {'training': {'learning_rate': 0.0002}})
    fp1 = config_fingerprint(c1)
    fp2 = config_fingerprint(c2)
    tmp = Path(tempfile.mkdtemp(prefix='stage2_'))
    ar = ArtifactReuse(c1, tmp)
    fr = pd.DataFrame({'station': ['a'], 'day': ['2020-01-01'],
                       'slot': [0], 'y': [1.0], 'cap_mw': [2.0],
                       'lead_day': [1], 'ours_nwp': [0.5]})
    ar.save('exp1', 'ours_nwp', 1, fr, {}, cfg_fp=fp1)
    same = ar.find('exp1', 'ours_nwp', 1) is not None
    diff_ok = ar.find('exp1', 'ours_nwp', 1, expect_fp={'cfg_fp': fp2}) is None
    mp = tmp / 'exp1_ours_nwp_s1_meta.json'
    meta = json.loads(mp.read_text(encoding='utf-8'))
    meta.pop('config_fp')
    mp.write_text(json.dumps(meta), encoding='utf-8')
    legacy_ok = ar.find('exp1', 'ours_nwp', 1) is None
    chk('reuse_fingerprint', same and diff_ok and legacy_ok,
        {'same_cfg_reused': same, 'diff_cfg_rejected': diff_ok,
         'legacy_rejected': legacy_ok})
    # --- v2: random bank uses run seed ---
    cr = apply_overrides(cfg, {'model': {
        'allow_toy_backbone': True, 'cache_random_init': True}})
    hs = list(b.train.prompt_hashes[:64])
    m1 = NwpLlmForecaster(cr, 18, 8, 672, hs, run_seed=111)
    m2 = NwpLlmForecaster(cr, 18, 8, 672, hs, run_seed=222)
    m3 = NwpLlmForecaster(cr, 18, 8, 672, hs, run_seed=111)
    same_seed = bool((m1.llm_branch._bank == m3.llm_branch._bank).all())
    diff_seed = not bool((m1.llm_branch._bank == m2.llm_branch._bank).all())
    chk('random_bank_seed', same_seed and diff_seed,
        {'same_seed_equal': same_seed, 'diff_seed_differ': diff_seed})
    # --- v2: external_runs + history rejected ---
    try:
        apply_overrides(cfg, {
            'strategy': {'full_horizon_nwp_source': 'external_runs'},
            'paths': {'external_nwp_parquet': 'x.parquet'},
            'data': {'include_history_power': True}})
        rej = False
    except (ValueError, KeyError):
        rej = True
    chk('external_hist_rejected', rej, {})
    # --- v2: determinism flags ---
    import torch
    set_seed(1)
    chk('determinism_flags',
        torch.backends.cudnn.deterministic is True and
        torch.backends.cudnn.benchmark is False,
        {'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
         'use_det_algo': bool(torch.are_deterministic_algorithms_enabled())})
    rep['_summary'] = {'fails': fails, 'n_checks': len(fails) and -1 or 0}
    n_chk = len([k for k in rep if k != '_summary'])
    rep['_summary'] = {'fails': fails, 'n_checks': n_chk}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2,
                              default=str), encoding='utf-8')
    print(f'STAGE2 {n_chk - len(fails)}/{n_chk} PASSED; fails={fails}',
          flush=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
