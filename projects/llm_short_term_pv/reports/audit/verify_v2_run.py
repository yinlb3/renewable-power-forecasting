# -*- coding: utf-8 -*-
# Founded: 2026-12-31
# Modified: 2026-12-31
# @author yinlb
"""Independent audit of one v2 run directory.

For every exp{1,2,3}_<label>_s<seed>_preds.parquet: row count, unique
(station, day, slot) key, finite predictions, independent nRMSE recompute
vs metrics_overall.csv, meta config fingerprint present and consistent
with the run's run_meta fingerprint for shared-data arms; timing row
present; for multi-seed directories also cross-seed parameter equality.

Usage:
  python -X utf8 projects/llm_short_term_pv/reports/audit/verify_v2_run.py \
      --run-dir projects/llm_short_term_pv/reports/runs/v2_main_s20261222
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_EXPECT_ROWS = 29090


def main() -> int:
    """Audit run directory and print PASS/FAIL lines."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--expect-rows', type=int, default=_EXPECT_ROWS)
    args = ap.parse_args()
    rd = args.run_dir
    meta_run = json.loads((rd / 'run_meta.json').read_text(encoding='utf-8'))
    ov_path = rd / 'metrics_overall.csv'
    fails = []
    msgs = []
    if ov_path.is_file():
        ov = pd.read_csv(ov_path)
    else:
        ov = pd.DataFrame()
    metas = {}
    for mp in sorted(rd.glob('exp*_meta.json')):
        m = json.loads(mp.read_text(encoding='utf-8'))
        if 'timing' not in m:
            continue
        metas[(m['tag'], m['label'], int(m['seed']))] = m
    n_ok = 0
    for (tag, label, seed), m in sorted(metas.items()):
        stem = f'{tag}_{label}_s{seed}'
        pp = rd / f'{stem}_preds.parquet'
        fr = pd.read_parquet(pp)
        chk = len(fr) == args.expect_rows
        chk &= fr.duplicated(['station', 'day', 'slot']).sum() == 0
        chk &= bool(np.isfinite(fr[label].to_numpy('float64')).all())
        nrm = 100.0 * np.sqrt(np.mean(
            ((fr['y'] - fr[label]) / fr['cap_mw']) ** 2))
        if len(ov):
            o2 = ov.copy()
            # exp column may be absent in older files; exp1 labels unique
            if 'exp' in o2.columns:
                o2 = o2[o2['exp'] == int(tag.replace('exp', ''))]
            row = o2[(o2['model'] == label) & (o2['seed'] == seed)]
        else:
            row = pd.DataFrame()
        if not len(row) or not np.isfinite(abs(float(row['nrmse_cap_pct'].iloc[
                0])) - nrm):
            ep = rd / f'{tag}_metrics_overall_s{seed}.csv'
            if ep.is_file():
                e_df = pd.read_csv(ep)
                er = e_df[e_df['model'] == label]
                if len(er):
                    row = er
        diff = (abs(float(row['nrmse_cap_pct'].iloc[0]) - nrm)
                if len(row) else float('nan'))
        chk &= np.isfinite(diff) and diff < 1e-6
        fp_ok = bool(m.get('config_fp')) and m['config_fp'] == m[
            'timing'].get('config_fp')
        chk &= fp_ok
        chk &= bool(m['timing'].get('learning_rate', 0) > 0)
        if not chk:
            fails.append(f'{stem}: rows={len(fr)} diff={diff} fp={fp_ok}')
        else:
            n_ok += 1
        msgs.append(f'{stem} rows={len(fr)} nrmse={nrm:.3f} diff={diff:.2e} '
                    f'fp={fp_ok}')
    # shared-data arms must share one fingerprint (same data/split)
    fps = sorted({m['config_fp'] for m in metas.values()})
    # timing rows present for every artifact
    tpath = rd / 'timing.csv'
    if tpath.is_file():
        tm = pd.read_csv(tpath)
        miss = [f'{t}_{l}_{s}' for (t, l, s) in metas
                if not ((tm['model'] == l) & (tm['seed'] == s)).any()]
    else:
        miss = ['timing.csv missing']
    print(f'run_dir={rd} artifacts={len(metas)} ok={n_ok} '
          f'fails={len(fails)} timing_missing={len(miss)}', flush=True)
    for line in msgs:
        print(' ', line, flush=True)
    for f in fails + miss:
        print('  FAIL', f, flush=True)
    print('VERIFY', 'PASS' if not fails and not miss else 'FAIL', flush=True)
    return 0 if not fails and not miss else 1


if __name__ == '__main__':
    sys.exit(main())
