# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-24
# @author yinlb
"""Zero-dependency repository hygiene and syntax checks (stdlib only).

Runs in CI and locally without installing any package. Checks:
1. Git index contains no forbidden tracked artifacts (PDF, parquet,
   zip, whl, part, logs, Office files) and no oversized tracked file.
2. refs/papers/ has no tracked non-PDF files.
3. Project-owned Python files parse cleanly via ast.parse, use UTF-8
   without BOM, have no Windows drive-letter hardcoded paths, and do
   not exceed 1000 lines.
4. Tracked JSON files parse as valid JSON.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

FORBIDDEN_SUFFIXES = {
    '.pdf', '.parquet', '.zip', '.rar', '.whl', '.part', '.log', '.xlsx',
    '.xls', '.docx', '.doc', '.pth', '.ckpt',
}
MAX_TRACKED_BYTES = 10 * 1024 * 1024
DRIVE_PATH = re.compile(r'\b[A-Za-z]:[\\/](?:Users|ProgramData|Program Files)')


def _git_tracked_files() -> list[str]:
    """Return index-tracked plus new non-ignored candidate files.

    In CI (clean checkout after commit) this equals tracked files. Locally
    before staging, new non-ignored files are also checked, while files
    excluded by .gitignore (PDFs, parquet, data) stay excluded.
    """
    out = subprocess.run(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard'],
        cwd=str(ROOT), capture_output=True,
        text=True, encoding='utf-8', check=True,
    ).stdout
    return sorted({line for line in out.splitlines() if line.strip()})


def _own_python_files(tracked: list[str]) -> list[Path]:
    """Select project-owned Python files, excluding vendored snapshots."""
    skip_parts = {
        'vendor', 'zju_pv_power', 'ltsf_linear_repo', 'MATNet_src',
    }
    files = []
    for rel in tracked:
        if not rel.endswith('.py'):
            continue
        path = Path(rel)
        if set(path.parts) & skip_parts:
            continue
        if rel.startswith(('refs/',)) and 'PVODataset_repo' in rel:
            continue
        if rel.startswith((
            'work/pv_public/', 'core/', 'cases/', 'scripts/'
        )):
            files.append(ROOT / path)
    return sorted(files)


def main() -> int:
    """Run all checks and print a concise English report."""
    print('repo_check.py started', flush=True)
    tracked = _git_tracked_files()
    problems: list[str] = []

    for rel in tracked:
        path = ROOT / rel
        suffix = path.suffix.lower()
        if suffix in FORBIDDEN_SUFFIXES:
            problems.append(f'Forbidden tracked artifact: {rel}')
        if rel.startswith('refs/papers/') and suffix != '.pdf':
            problems.append(f'Non-PDF tracked in refs/papers/: {rel}')
        if path.is_file() and path.stat().st_size > MAX_TRACKED_BYTES:
            problems.append(f'Tracked file exceeds 10 MiB: {rel}')
        if suffix == '.json':
            try:
                json.loads(path.read_text(encoding='utf-8'))
            except Exception as exc:
                problems.append(f'Invalid JSON in {rel}: {exc}')

    py_files = _own_python_files(tracked)
    for path in py_files:
        raw = path.read_bytes()
        rel = str(path.relative_to(ROOT))
        if raw.startswith(b'\xef\xbb\xbf'):
            problems.append(f'UTF-8 BOM found: {rel}')
        text = raw.decode('utf-8')
        try:
            ast.parse(text, filename=rel)
        except SyntaxError as exc:
            problems.append(f'Syntax error in {rel}: {exc}')
        n_lines = len(text.splitlines())
        if n_lines > 1000:
            problems.append(f'File exceeds 1000 lines ({n_lines}): {rel}')
        for lineno, line in enumerate(text.splitlines(), 1):
            if DRIVE_PATH.search(line):
                problems.append(
                    f'Hardcoded drive path at {rel}:{lineno}'
                )

    if problems:
        print(f'FAILED with {len(problems)} issue(s):', flush=True)
        for item in problems:
            print(f'  - {item}', flush=True)
        return 1

    print(
        f'ALL CHECKS PASSED: {len(tracked)} tracked files scanned, '
        f'{len(py_files)} Python files parsed cleanly.',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
