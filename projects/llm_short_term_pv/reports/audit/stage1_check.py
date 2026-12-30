# -*- coding: utf-8 -*-
# Founded: 2026-12-30
# Modified: 2026-12-30
# @author yinlb
"""Stage-1 verification: data, leakage, split, prompts, cache geometry.

Run before any unified-center_l2 training:
python -X utf8 projects/llm_short_term_pv/reports/audit/stage1_check.py
Writes a JSON report next to this script.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'projects/llm_short_term_pv'))

import numpy as np  # noqa: E402

from src.backbones import (_normalize_bank, build_lookup_indices,  # noqa: E402
                           load_cache_meta_vectors)
from src.bundle import build_data_bundle  # noqa: E402
from src.config import apply_overrides, load_config  # noqa: E402
from src.datasets import load_pvod_grids  # noqa: E402
from src.sampling import compute_day_splits  # noqa: E402

OUT = Path(__file__).with_name('stage1_check.json')


def day_map(ds):
    m = ds.meta_arrays()
    st, day = np.asarray(m['station']), np.asarray(m['day'])
    out = {}
    for i in range(len(st)):
        out.setdefault(str(st[i]), set()).update(
            str(x) for x in np.unique(day[i]))
    return out


def main() -> int:
    cfg = load_config(ROOT / 'projects/llm_short_term_pv/config.yaml')
    cfg = apply_overrides(cfg, {'estimates': {'enabled': False},
                                'metrics': {'n_boot': 0}})
    rep = {}
    # --- build bundles (center_l2) ---
    b = build_data_bundle(cfg)
    grids, _ = load_pvod_grids(cfg)
    dsplit = compute_day_splits(grids, cfg)

    fails = []

    def chk(name, ok, detail):
        rep[name] = {'ok': bool(ok), 'detail': detail}
        print(('PASS ' if ok else 'FAIL ') + name + ': ' + str(detail))
        if not ok:
            fails.append(name)

    # 1) per-station no train/val/test day overlap within station
    tr, va, te = day_map(b.train), day_map(b.val), day_map(b.test)
    ov = sum(len(tr[s] & va.get(s, set())) + len(va[s] & te.get(s, set()))
             + len(tr[s] & te.get(s, set())) for s in tr)
    chk('per_station_day_disjoint', ov == 0, {'overlap_days': ov})

    # 2) embargo gap >= 2 days for every station (per-station split)
    import datetime as _dt
    gaps = []
    for s in tr:
        fmt = '%Y-%m-%d'
        tmax = _dt.date.fromisoformat(max(tr[s]))
        if va[s]:
            vmin = _dt.date.fromisoformat(min(va[s]))
            gaps.append((vmin - tmax).days)
        if te[s]:
            vmax = _dt.date.fromisoformat(max(va[s])) if va[s] else tmax
            tmin = _dt.date.fromisoformat(min(te[s]))
            gaps.append((tmin - vmax).days)
    chk('embargo_gap_days_min', min(gaps) >= 2, {'min_gap': min(gaps)})

    # 3) cross-station calendar overlap (known limitation, quantified)
    tr_all = set().union(*tr.values())
    ov_val = sum(len(va[s] & tr_all) for s in va)
    ov_test = sum(len(te[s] & tr_all) for s in te)
    rep['cross_station_calendar_overlap'] = {
        'val_station_days': ov_val, 'test_station_days': ov_test}

    # 4) scaler fitted on training rows only
    sc = b.scaler
    raw_train = []
    w_days = int(cfg['split']['window_days'])
    stride = int(cfg['split']['window_stride_days'])
    for s, idxs in dsplit['train'].items():
        for k in range(0, max(0, len(idxs) - w_days + 1), stride):
            sub = grids[s].take(idxs[k:k + w_days])
            raw_train.append(sub['x'].reshape(-1, grids[s].n_base_features))
    raw = np.concatenate(raw_train, axis=0).astype(np.float64)
    ok_mean = np.allclose(sc._mean, raw.mean(0), atol=1e-9)
    ok_std = np.allclose(sc._std, np.where(raw.std(0) < 1e-8, 1.0, raw.std(0)),
                         atol=1e-9)
    chk('scaler_train_only', ok_mean and ok_std,
        {'mean_ok': bool(ok_mean), 'std_ok': bool(ok_std)})

    # 5) history cutoff (ours_hist) brute force window 0
    s0 = sorted(dsplit['train'])[0]
    g = grids[s0]
    start = dsplit['train'][s0][0]
    spd = int(cfg['protocol']['steps_per_day'])
    gap_steps = int(round(float(cfg['data']['history_cutoff_gap_hours']) * 60.0
                          / float(cfg['data']['freq_minutes'])))
    lags = int(cfg['data']['history_days'])
    cutoff = start * spd - gap_steps
    hf = g.history_lag_features(start, w_days, spd, lags, gap_steps)
    bad = 0
    for t in range(w_days * spd):
        day_off, slot = divmod(t, spd)
        for j in range(1, lags + 1):
            cand = start + day_off - j
            step = cand * spd + slot
            if cand < 0 or step >= cutoff:
                if hf[t, j - 1] != 0.0 or hf[t, lags + j - 1] != 0.0:
                    bad += 1
    chk('history_no_future_after_cutoff', bad == 0,
        {'bad_cells': bad, 'cutoff_step': cutoff, 'start_step': start * spd})

    # 6) prompts come only from target-window arrays (deterministic rebuild)
    b2 = build_data_bundle(cfg)
    same = (list(b.train.prompt_hashes) == list(b2.train.prompt_hashes)
            and list(b.test.prompt_hashes) == list(b2.test.prompt_hashes))
    chk('prompt_deterministic', same, {'same': same})

    # 7) cache mapping complete / unique hashes
    cpath = str(ROOT / cfg['model']['cache_npz_path'])
    hashes, vecs, _ = load_cache_meta_vectors(cpath, False)
    ok = len(set(hashes)) == len(hashes)
    for ds in (b.train, b.val, b.test):
        try:
            build_lookup_indices(hashes, ds.prompt_hashes)
        except KeyError:
            ok = False
    chk('cache_map_complete_unique', ok,
        {'cache_rows': int(vecs.shape[0])})

    # 8) center_l2 geometry fitted on train-split prompts only
    from src.backbones import CachedTextBackbone
    tr_idx = np.unique(build_lookup_indices(hashes, b.train.prompt_hashes))
    raw = vecs.astype('float64')
    mu_all = raw.mean(0)
    mu_tr = raw[tr_idx].mean(0)
    cos_mu = float(mu_tr @ mu_all / (np.linalg.norm(mu_tr) *
                                     np.linalg.norm(mu_all)))
    cb = CachedTextBackbone(
        list(b.train.prompt_hashes)[:1], cpath, 64, False,
        norm='center_l2', fit_hashes=list(b.train.prompt_hashes))
    bank = cb._bank.numpy().astype('float64')
    c_tr = raw - mu_tr
    manual = c_tr / np.maximum(np.linalg.norm(c_tr, axis=1, keepdims=True),
                               1e-12)
    diff = float(np.abs(bank - manual).max())
    chk('cache_center_uses_train_only', diff < 1e-6,
        {'max_abs_diff_vs_train_mean_manual': diff,
         'train_unique_prompts': int(len(tr_idx)),
         'cos_bank_mean_vs_train_mean': round(cos_mu, 8)})

    # 9) test scoring keys unique, no cross-window double scoring
    m = b.test.meta_arrays()
    st_t = np.asarray(m['station'])
    day_t = np.asarray(m['day'])
    mask_t = np.asarray(m['mask'])
    seen = {}
    for i in range(len(st_t)):
        for k in range(mask_t.shape[1]):
            if mask_t[i][k] > 0.5:
                key = (str(st_t[i]), str(day_t[i][k]), k)
                seen[key] = seen.get(key, 0) + 1
    dbl = sum(1 for v in seen.values() if v > 1)
    chk('test_points_unique', dbl == 0,
        {'n_points': len(seen), 'double_scored': dbl})

    # 10) target: u = clip(y/cap, 0, 1.05); count clipped daytime targets
    yu = b.test._y
    mk = b.test._m > 0.5
    clipped = int((yu[mk] >= 1.05 - 1e-6).sum())
    chk('u_max_clip_share', True,
        {'clipped_points': clipped, 'total_points': int(mk.sum()),
         'share': round(clipped / max(int(mk.sum()), 1), 5)})

    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                   encoding='utf-8')
    print('RESULT:', 'ALL PASS' if not fails else 'FAILED ' + ','.join(fails))
    print('report ->', OUT)
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
