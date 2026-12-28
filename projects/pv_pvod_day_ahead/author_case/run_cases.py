# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Run all PVOD 2021 author-case scripts with the right PYTHONPATH.

Launches each step as a subprocess with PYTHONPATH pointing to the local
patched vendor packages and the author source folder, so callers only need
an activated Python environment meeting requirements.txt (no manual path
export and no absolute interpreter paths). Checks required local inputs
first and prints precise recovery instructions if anything is missing.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_CONFIG = HERE / 'config.yaml'

MCCLEAR_SOURCE_URL = (
    'http://www.soda-pro.com/web-services/radiation/cams-mcclear'
)


def _load_paths(config_path: Path) -> dict:
    """Load author_rep YAML paths resolved against the repository root."""
    with config_path.open(encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    return {k: (ROOT / v).resolve() for k, v in cfg['paths'].items()}


def _missing_inputs(paths: dict) -> list[Path]:
    """Return required local input files that are currently missing."""
    mcclear = paths['datasets'] / 'McClear'
    candidates = [
        paths['raw_data'] / 'metadata.csv',
        paths['raw_data'] / 'station07.csv',
        paths['processed'],
        mcclear / 's7_clr_data_17-19.csv',
        mcclear / 's7_clr_data.csv',
        mcclear / 's7_clr_data_6-7.csv',
    ]
    return [p for p in candidates if not p.is_file()]


def _print_missing(missing: list[Path], paths: dict) -> None:
    """Explain where to obtain missing PVOD raw and McClear inputs."""
    print('Author-case inputs are missing locally:', flush=True)
    for item in missing:
        print(f'  MISSING: {item}', flush=True)
    print(
        '1. PVOD station CSVs and metadata come from the public PVOD v5 '
        'archive. Run: python -X utf8 '
        'projects/pv_pvod_day_ahead/prepare_data.py '
        '(see projects/pv_pvod_day_ahead/README.md).',
        flush=True,
    )
    mcclear_dir = paths['datasets'] / 'McClear'
    print(
        '2. McClear files (s7_clr_data.csv, s7_clr_data_17-19.csv, '
        's7_clr_data_6-7.csv) are fixed station07 clear-sky irradiance '
        'series downloaded by the PVOD authors from the SoDa CAMS-McClear '
        f'service ({MCCLEAR_SOURCE_URL}), distributed via the Solar '
        'Energy journal supplementary material / author package.',
        flush=True,
    )
    print(
        f'Copy them from your existing workspace into: {mcclear_dir} '
        '(or download from the author package). They are whitelisted '
        'in .gitignore as small fixed external input tables.',
        flush=True,
    )


def _run_step(script_name: str, extra: list[str], py_paths: list[Path]) -> None:
    """Run one sibling script in a clean child process with PYTHONPATH."""
    env = os.environ.copy()
    old_pp = env.get('PYTHONPATH', '')
    entries = [str(p) for p in py_paths]
    if old_pp:
        entries.append(old_pp)
    env['PYTHONPATH'] = os.pathsep.join(entries)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['OMP_NUM_THREADS'] = '8'
    env['MKL_NUM_THREADS'] = '8'
    cmd = [
        sys.executable, '-B', '-X', 'utf8',
        str(HERE / script_name), *extra,
    ]
    print(f'Running: {script_name} {" ".join(extra)}'.rstrip(), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def main() -> int:
    """Run baseline demo, audit, corrected demo and March 6 corrected run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    start = time.monotonic()
    print('Program run_cases.py started', flush=True)
    paths = _load_paths(args.config.resolve())
    missing = _missing_inputs(paths)
    if missing:
        _print_missing(missing, paths)
        return 2

    vendor = paths['vendor']
    src = paths['src']
    steps = [
        ('run_author_demo.py', [], [vendor, src]),
        ('audit_author_demo.py', [], [vendor, src]),
        ('corrected_demo.py', [], [vendor]),
        (
            'corrected_demo.py',
            [
                '--start-bjt', '2019-03-06 00:00',
                '--end-bjt', '2019-03-07 00:00',
                '--out-prefix', 'demo_march6_corrected',
            ],
            [vendor],
        ),
    ]
    try:
        for name, extra, pp in steps:
            _run_step(name, extra, pp)
    except subprocess.CalledProcessError as exc:
        print(
            f'ERROR: step {exc.cmd} failed with exit code {exc.returncode}',
            flush=True,
        )
        return 1

    elapsed = time.monotonic() - start
    print(
        f'Program run_cases.py finished, total time {elapsed:.1f}s; '
        f'reports at {paths["reports"]}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
