# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-23
# @author yinlb
"""Parent orchestrator for Cross-Unet gates and full GPU training.

Runs each compute stage in an isolated subprocess with:
  - cwd set to the local git-ignored zju_pv_power snapshot;
  - PYTHONPATH passed via env (no sys.path modification in project code);
  - CUDA_VISIBLE_DEVICES='0' for GPU stages ('' for sentinel);
  - live unbuffered stdout/stderr log files and wall-time timeout.

Gate outputs go to git-ignored logs under the PVOD case directory; the full
stage writes
business-day-ahead predictions to reports/cross_unet_business_day_ahead.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from io import StringIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ZJU_ROOT = ROOT / 'projects/pv_pvod_day_ahead/local_src/zju_pv_power'
DEFAULT_PARQUET = ROOT / 'projects/pv_pvod_day_ahead/data/pvod_15min.parquet'
LOG_DIR = ROOT / 'projects/pv_pvod_day_ahead/logs/cu_gate'


def _run_worker(args_list: list[str], timeout_sec: float,
                log_prefix: str, use_gpu: bool = True,
                script_name: str = 'cu_worker.py') -> dict:
    """Run worker subprocess with unbuffered live logs and timeout."""
    worker = Path(__file__).resolve().parent / script_name
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env['PYTHONPATH'] = (
        str(ZJU_ROOT) + os.pathsep + env['PYTHONPATH']
        if 'PYTHONPATH' in env else str(ZJU_ROOT)
    )
    env['PYTHONUNBUFFERED'] = '1'
    env['CUDA_VISIBLE_DEVICES'] = '0' if use_gpu else ''
    n_cpu = os.cpu_count() or 8
    env['OMP_NUM_THREADS'] = str(n_cpu)
    env['MKL_NUM_THREADS'] = str(n_cpu)
    cmd = [sys.executable, '-u', '-X', 'utf8', str(worker), *args_list]
    started = time.time()
    print(f'[cu_gate] launching: {" ".join(cmd)}', flush=True)
    out_log = LOG_DIR / f'{log_prefix}_stdout.log'
    err_log = LOG_DIR / f'{log_prefix}_stderr.log'
    timed_out = False
    with out_log.open('w', encoding='utf-8') as fo, err_log.open(
        'w', encoding='utf-8',
    ) as fe:
        try:
            proc = subprocess.run(
                cmd, cwd=str(ZJU_ROOT), env=env, stdout=fo, stderr=fe,
                timeout=timeout_sec,
            )
            code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            code = -9
            fe.write(f'\nTIMEOUT after {timeout_sec}s\n')
            fe.flush()
    elapsed = time.time() - started
    return {
        'returncode': code,
        'timed_out': timed_out,
        'elapsed_wall_sec': round(elapsed, 2),
        'stdout_log': str(out_log.relative_to(ROOT)),
        'stderr_log': str(err_log.relative_to(ROOT)),
    }


def cmd_audit(args: argparse.Namespace) -> int:
    """Audit zip CSV timestamps and power values against PVOD parquet."""
    started = time.time()
    print('[Gate C1] auditing zip CSV files against PVOD parquet...',
          flush=True)
    df = pd.read_parquet(args.parquet)
    report: dict = {'parquet_rows': int(len(df)), 'files': {}}
    names = ['S-1.csv', 'S-2.csv', 'S-3.csv', 'S-4.csv']
    with zipfile.ZipFile(ZJU_ROOT / 'full_dataset.zip') as zf:
        all_names = zf.namelist()
        report['zip_members'] = [n for n in all_names if n.endswith('.csv')]
        for name in names:
            member = next(
                (n for n in all_names if n.endswith('/' + name) or n == name),
                None,
            )
            if member is None:
                report['files'][name] = {'error': 'not found in zip'}
                continue
            with zf.open(member) as f:
                raw_text = f.read().decode('utf-8-sig')
            csv_df = pd.read_csv(StringIO(raw_text))
            t_col = next(
                (c for c in csv_df.columns if c.lower() in
                 ('time', 'date', 'date_time', 'datetime')), None,
            )
            if t_col is None:
                report['files'][name] = {
                    'error': 'no time column',
                    'columns': list(csv_df.columns),
                }
                continue
            csv_df['t'] = pd.to_datetime(csv_df[t_col])
            item: dict = {
                'columns': list(csv_df.columns),
                'n_rows': int(len(csv_df)),
                'time_min': str(csv_df['t'].min()),
                'time_max': str(csv_df['t'].max()),
            }
            # Match strictly WITHIN each candidate station to avoid
            # cross-station many-to-many timestamp joins.
            best_candidates = []
            for st_id, g in df.groupby('station'):
                for label, col in (
                    ('date_time_utc', 'date_time_utc'),
                    ('valid_bjt', 'valid_bjt'),
                ):
                    g2 = g[[col, 'power']].copy()
                    g2['join_key'] = pd.to_datetime(g2[col])
                    m = csv_df.merge(
                        g2[['join_key', 'power']],
                        left_on='t', right_on='join_key',
                        how='inner', suffixes=('', '_pq'),
                        validate='one_to_one',
                    )
                    n_m = int(len(m))
                    if n_m < 100:
                        continue
                    entry = {
                        'station': str(st_id), 'time_basis': label,
                        'n_matched_rows': n_m,
                        'matched_frac_of_csv': round(
                            n_m / max(len(csv_df), 1), 4,
                        ),
                    }
                    if 'power' in m.columns:
                        entry['power_corr'] = round(
                            float(m['power'].corr(m['power_pq'])), 6,
                        )
                        entry['power_mae_diff'] = round(
                            float((m['power'] - m['power_pq']).abs().mean()),
                            6,
                        )
                    best_candidates.append(entry)
            best_candidates.sort(
                key=lambda e: -e.get('power_corr', -1.0),
            )
            item['best_matches_top3'] = best_candidates[:3]
            item['n_candidate_matches'] = len(best_candidates)
            report['files'][name] = item
            print(
                f'  {name}: csv_rows={item["n_rows"]} '
                f'best_matches_top3={best_candidates[:3]}',
                flush=True,
            )
    report['elapsed_sec'] = round(time.time() - started, 2)
    out = LOG_DIR / 'csv_audit_station_match.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(f'[Gate C1] audit saved to {out}', flush=True)
    return 0


def cmd_sentinel(args: argparse.Namespace) -> int:
    """Run subprocess leakage sentinel test on custom window adapter."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    res_json = LOG_DIR / 'sentinel_result.json'
    info = _run_worker(
        [
            '--task', 'sentinel', '--parquet', str(args.parquet),
            '--report-json', str(res_json), '--threads', '8',
        ],
        timeout_sec=args.timeout_sec,
        log_prefix='sentinel',
    )
    info['result_json_exists'] = res_json.exists()
    if res_json.exists():
        payload = json.loads(res_json.read_text(encoding='utf-8'))
        info['result'] = payload
        print(json.dumps(payload, indent=1), flush=True)
    else:
        info['result'] = None
        print('[Gate C2] worker did not write result json.', flush=True)
    (LOG_DIR / 'sentinel_gate.json').write_text(
        json.dumps(info, indent=1) + '\n', encoding='utf-8',
    )
    return 0 if (info['result'] and
                 info['result'].get('sentinel_passed')) else 2


def cmd_smoke(args: argparse.Namespace) -> int:
    """Run 1-fold 1-epoch CPU smoke training with hard timeout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    res_json = LOG_DIR / 'smoke_gpu_result.json'
    info = _run_worker(
        [
            '--task', 'smoke_train', '--parquet', str(args.parquet),
            '--report-json', str(res_json),
            '--threads', str(os.cpu_count() or 8),
            '--fold-index', str(args.fold_index),
            '--batch-size', str(args.batch_size), '--device', 'cuda',
        ],
        timeout_sec=args.timeout_sec,
        log_prefix='smoke_gpu_1epoch', use_gpu=True,
    )
    info['result_json_exists'] = res_json.exists()
    if res_json.exists():
        r = json.loads(res_json.read_text(encoding='utf-8'))
        info['result'] = r
        sec_ep = r.get('epoch_train_sec')
        if sec_ep:
            info['extrapolation'] = {
                'sec_per_epoch_measured': sec_ep,
                'est_hours_87folds_x_10epochs': round(
                    sec_ep * 10 * 87 / 3600.0, 2,
                ),
                'est_hours_87folds_x_100epochs': round(
                    sec_ep * 100 * 87 / 3600.0, 2,
                ),
            }
        print(json.dumps(info.get('extrapolation', {}), indent=1), flush=True)
    (LOG_DIR / 'smoke_gate.json').write_text(
        json.dumps(info, indent=1) + '\n', encoding='utf-8',
    )
    return 0 if info['returncode'] == 0 else 2


def cmd_full(args: argparse.Namespace) -> int:
    """Run full-budget 87-fold Cross-Unet training on GPU."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = args.out_dir or (
        ROOT / 'projects/pv_pvod_day_ahead/reports'
        / 'cross_unet_business_day_ahead'
    )
    parts_dir = args.parts_dir or (
        ROOT / 'projects/pv_pvod_day_ahead/logs/cu_full_parts_aligned48h'
    )
    info = _run_worker(
        [
            '--parquet', str(args.parquet),
            '--out-dir', str(out_dir),
            '--only-fold', str(args.only_fold),
            '--parts-dir', str(parts_dir),
        ],
        timeout_sec=args.timeout_sec,
        log_prefix=args.log_prefix,
        use_gpu=True,
        script_name='cu_full_train.py',
    )
    summary_path = out_dir / 'summary.json'
    info['summary_exists'] = summary_path.exists()
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding='utf-8'))
        info['headline'] = {
            k: s.get(k) for k in
            ('nrmse_cap_pct', 'ci95_low', 'ci95_high', 'n', 'n_folds')
        }
    (LOG_DIR / f'{args.log_prefix}_run_info.json').write_text(
        json.dumps(info, indent=2) + '\n', encoding='utf-8',
    )
    print(json.dumps(info, indent=2), flush=True)
    return 0 if info['returncode'] == 0 else 2


def main() -> None:
    """Dispatch Cross-Unet readiness gates or full GPU training."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p_a = sub.add_parser('audit', help='C1: CSV vs parquet alignment audit')
    p_a.add_argument('--parquet', type=Path, default=DEFAULT_PARQUET)
    p_s = sub.add_parser('sentinel', help='C2: no-leakage sentinel forward')
    p_s.add_argument('--parquet', type=Path, default=DEFAULT_PARQUET)
    p_s.add_argument('--timeout-sec', type=float, default=600.0)
    p_m = sub.add_parser('smoke', help='C3: 1-fold 1-epoch GPU smoke')
    p_m.add_argument('--parquet', type=Path, default=DEFAULT_PARQUET)
    p_m.add_argument('--fold-index', type=int, default=40)
    p_m.add_argument('--batch-size', type=int, default=128)
    p_m.add_argument('--timeout-sec', type=float, default=3600.0)
    p_f = sub.add_parser('full', help='Full 87-fold GPU training')
    p_f.add_argument('--parquet', type=Path, default=DEFAULT_PARQUET)
    p_f.add_argument('--out-dir', type=Path, default=None)
    p_f.add_argument('--only-fold', type=int, default=-1)
    p_f.add_argument('--parts-dir', type=Path, default=None)
    p_f.add_argument('--log-prefix', default='cu_full_48h')
    p_f.add_argument('--timeout-sec', type=float, default=86400.0)
    args = parser.parse_args()
    if args.command == 'audit':
        code = cmd_audit(args)
    elif args.command == 'sentinel':
        code = cmd_sentinel(args)
    elif args.command == 'smoke':
        code = cmd_smoke(args)
    else:
        code = cmd_full(args)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
