# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Unified experiment entry (check-plan, list, demo and formal runs).

Examples (from any working directory):
  python -X utf8 projects/llm_short_term_pv/run_exp.py --list
  python -X utf8 projects/llm_short_term_pv/run_exp.py --check-plan
  python -X utf8 projects/llm_short_term_pv/run_exp.py --demo
  python -X utf8 run_exp.py --exp 1,4 --run-dir <new_dir>
"""

import argparse
import sys
from pathlib import Path

from src.config import load_config
from src.experiments import build_plan
from src.runner import ExperimentRunner


def _parse_ids(raw: str, plan: dict) -> list[int]:
    if str(raw).strip().lower() == 'all':
        return sorted(plan.keys())
    ids = [int(x.strip()) for x in str(raw).split(',') if x.strip()]
    bad = [i for i in ids if i not in plan]
    if bad:
        raise ValueError(f'Unknown experiment ids {bad}; available {
                sorted(plan.keys())}')
    return ids


def main() -> int:
    """Parse CLI arguments and run requested static or experiment tasks."""
    pdir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description='LLM short-term PV unified experiment CLI.')
    parser.add_argument('--config', type=Path, default=pdir / 'config.yaml')
    parser.add_argument(
        '--list', action='store_true', help='Print experiment plan and exit.')
    parser.add_argument(
        '--check-plan', action='store_true',
        help='Validate config and plan statically only.'
    )
    parser.add_argument(
        '--demo', action='store_true',
        help='Run tiny synthetic end-to-end demo for all experiments.'
    )
    parser.add_argument(
        '--exp',
        type=str, default='', help='Comma-separated ids (1,2,3,4) or all.'
    )
    parser.add_argument(
        '--run-dir', type=Path,
        default=None, help='New output dir (must not exist).'
    )
    parser.add_argument(
        '--overrides', type=Path, default=None,
        help='Optional YAML override file (deep merged onto --config).'
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.overrides is not None:
        from src.config import apply_overrides as _apply_ovr
        import yaml as _yaml
        with Path(args.overrides).open('r', encoding='utf-8') as fh:
            _ov = _yaml.safe_load(fh) or {}
        cfg = _apply_ovr(cfg, _ov)
    plan = build_plan(cfg)
    if args.list:
        for k in sorted(plan.keys()):
            names = [e['label'] for e in plan[k]['entries']]
            print(f"exp{k}: {plan[k]['title']} -> {names}", flush=True)
        return 0
    if args.check_plan:
        print(f"Plan check PASSED for experiment ids: {sorted(plan.keys(
                    ))} (deep-only static check).", flush=True)
        return 0
    if args.demo:
        from src.config import apply_overrides
        from src.demo_data import make_demo_bundle
        demo_cfg = apply_overrides(cfg, {
            'split': {'window_days': 2, 'window_stride_days': 1},
            'strategy': {'infer_horizon_hours': 48},
            'model': {
                'd_model': 16, 'n_heads': 2, 'n_layers': 1,
                'context_patch_len': 12, 'context_patch_stride': 12,
                'allow_toy_backbone': True,
            },
            'training': {
                'device': 'cpu', 'epochs': 2, 'patience': 2,
                'batch_size': 4, 'eval_batch_size': 8,
            },
            'metrics': {'n_boot': 50},
            'experiments': {'artifacts': {'reuse': False}},
            'estimates': {'enabled': False},
        })
        b = make_demo_bundle(demo_cfg, n_days=36, n_stations=2)
        runner = ExperimentRunner(demo_cfg, bundle=b, allow_demo_toy=True)
        from src.utils import fresh_tmp_dir
        run_dir = fresh_tmp_dir('llm_pv_demo_') / 'run'
        summary = runner.run([1, 2, 3, 4], run_dir, seeds=[int(cfg['seed'])])
        print(f'DEMO PASSED; outputs written to {run_dir}', flush=True)
        print(f'Completed experiments: {sorted(summary.keys())}', flush=True)
        return 0
    if not args.exp or args.run_dir is None:
        msg = 'Specify --exp and --run-dir (or --demo/--check-plan).'
        print(msg, flush=True)
        return 1
    ids = _parse_ids(args.exp, plan)
    runner = ExperimentRunner(cfg)
    runner.run(ids, args.run_dir)
    print(f'Run complete: {args.run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
