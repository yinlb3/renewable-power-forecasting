# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Unified CLI entry for LLM power forecasting experiments (1-6).

Examples (after user authorizes running experiments and prepares deps):
  python -X utf8 projects/llm_power_forecast/run_exp.py --list
  python -X utf8 projects/llm_power_forecast/run_exp.py --check-plan
  python -X utf8 projects/llm_power_forecast/run_exp.py --exp 1 \
      --run-dir <new_dir>
  python -X utf8 projects/llm_power_forecast/run_exp.py --exp 1,2,3 \
      --run-dir <new_dir>
  python -X utf8 projects/llm_power_forecast/run_exp.py --exp all \
      --run-dir <new_dir>

Note: `transformers` is imported lazily only when HF LLM arms are instantiated.
The entry point never overwrites an existing run directory.
"""

import argparse
import sys
from pathlib import Path

from src import config, experiments, runner, utils

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_DIR / 'config.yaml'


def _print_experiment_list(cfg: dict) -> None:
    """Print available experiments and their planned arms (no execution)."""
    for exp_id in sorted(experiments.EXPERIMENT_REGISTRY.keys(), key=int):
        exp_obj = experiments.EXPERIMENT_REGISTRY[exp_id]()
        arms = exp_obj.build_arms(cfg)
        print(f'Experiment {exp_id} ({exp_obj.ALIAS}): {exp_obj.TITLE}')
        print(f'  Goal: {exp_obj.DESCRIPTION}')
        print(f'  Reference arm: {exp_obj.REFERENCE_ARM_ID}')
        for arm in arms:
            tags = ','.join(arm.tags) if arm.tags else '-'
            is_ext = arm.is_external_baseline
            mode = 'EXTERNAL_NO_TRAIN' if is_ext else arm.eval_mode
            print(
                f'    - {arm.arm_id:38s} model={arm.model_kind:16s} '
                f'mode={mode:20s} tags={tags}'
            )


def _check_plan(cfg: dict, exp_ids: list[str]) -> None:
    """
    Static configuration plan check (no data download, no model run).

    Validates every arm override against canonical config schema and checks
    reference arm ids exist in each experiment's arm list.
    """
    for exp_id in exp_ids:
        exp_obj = experiments.EXPERIMENT_REGISTRY[exp_id]()
        arms = exp_obj.build_arms(cfg)
        arm_ids = [a.arm_id for a in arms]
        if len(set(arm_ids)) != len(arm_ids):
            raise ValueError(
                f'Duplicate arm_id in experiment {exp_id}: {arm_ids}'
            )
        if exp_obj.REFERENCE_ARM_ID not in arm_ids:
            raise ValueError(
                f'Experiment {exp_id} reference arm {exp_obj.REFERENCE_ARM_ID} '
                f'is not in its arms {arm_ids}.'
            )
        for arm in arms:
            config.apply_overrides(cfg, arm.overrides)
    print(
        f'Plan check PASSED for experiment ids: {exp_ids} '
        '(static config check only).'
    )


def main() -> int:
    """Parse CLI arguments and dispatch list, plan-check or experiment runs."""
    parser = argparse.ArgumentParser(
        description=(
            'Unified entry for LLM-based PV power forecasting experiments. '
            'Existing output directories are never overwritten.'
        )
    )
    parser.add_argument(
        '--exp', type=str, default='',
        help='Experiment ids: e.g. 1, 1,3, exp2, or all.',
    )
    parser.add_argument(
        '--list', action='store_true',
        help='List experiments and arms then exit.',
    )
    parser.add_argument(
        '--check-plan', action='store_true',
        help='Run static config validation only (no data or model run).',
    )
    parser.add_argument(
        '--config', type=Path, default=DEFAULT_CONFIG,
        help='Path to canonical config.yaml.',
    )
    parser.add_argument(
        '--run-dir', type=Path, default=None,
        help='New output dir (must not exist; timestamped default if omitted).',
    )
    args = parser.parse_args()

    cfg = config.load_config(args.config)
    exp_ids = experiments.resolve_experiment_ids(args.exp) if args.exp else []

    if args.list:
        _print_experiment_list(cfg)
        return 0
    if args.check_plan:
        _check_plan(cfg, exp_ids if exp_ids else ['1', '2', '3', '4', '5', '6'])
        return 0
    if not exp_ids:
        parser.error('Specify --exp (e.g. --exp 1,2 or all), or use --list.')

    run_mgr = runner.ExperimentRunner(cfg, PROJECT_DIR)
    summary_path = run_mgr.run_experiments(exp_ids, args.run_dir)
    print(
        f'All requested experiments completed. Summary: {summary_path}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    print('Program run_exp.py started')
    timer = utils.Timer()
    exit_code = main()
    elapsed = utils.format_elapsed(timer.elapsed())
    print(f'Program run_exp.py finished, total time {elapsed}')
    sys.exit(exit_code)
