# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-31
# @author yinlb
"""Zero-dependency repository hygiene and syntax checks (stdlib only).

Runs in CI and locally without installing any package. Checks:
1. Git index contains no forbidden tracked artifacts (PDF, parquet,
   zip, whl, part, logs, Office files) and no oversized tracked file.
2. Project-owned Python files parse cleanly via ast.parse, use UTF-8
   without BOM, have no Windows drive-letter hardcoded paths, and do
   not exceed 1000 lines.
3. Tracked JSON files parse as valid JSON.
4. Tracked Markdown relative links resolve to existing local files.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_SUFFIXES = {
    '.pdf', '.parquet', '.zip', '.rar', '.whl', '.part', '.log', '.xlsx',
    '.xls', '.docx', '.doc', '.pth', '.ckpt',
}
MAX_TRACKED_BYTES = 10 * 1024 * 1024
DRIVE_PATH = re.compile(r'\b[A-Za-z]:[\\/](?:Users|ProgramData|Program Files)')
MD_LINK = re.compile(r'\[[^\]]*\]\(([^)]+)\)')


def _git_tracked_files() -> list[str]:
    """Return index-tracked plus new non-ignored candidate files.

    In CI (clean checkout after commit) this equals tracked files. Locally
    before staging, new non-ignored files are also checked, while files
    excluded by .gitignore (PDFs, parquet, data) stay excluded.
    """
    out = subprocess.run(
        [
            'git', '-c', 'core.quotepath=false', 'ls-files', '-z',
            '--cached', '--others', '--exclude-standard',
        ],
        cwd=str(ROOT), capture_output=True, check=True,
    ).stdout.decode('utf-8')
    return sorted({p for p in out.split('\0') if p.strip()})


def _own_python_files(tracked: list[str]) -> list[Path]:
    """Select project-owned Python files, excluding vendored snapshots."""
    skip_parts = {
        'vendor', 'zju_pv_power', 'ltsf_linear_repo', 'MATNet_src',
        'local_src', 'cross_unet_review_pack',
    }
    files = []
    for rel in tracked:
        if not rel.endswith('.py'):
            continue
        path = Path(rel)
        if set(path.parts) & skip_parts:
            continue
        if rel.startswith(('projects/', 'core/', 'scripts/')):
            files.append(ROOT / path)
    return sorted(files)


def _markdown_link_errors(tracked: list[str]) -> tuple[int, list[str]]:
    """Check relative Markdown links point to existing local files."""
    errors: list[str] = []
    md_files = [rel for rel in tracked if rel.endswith('.md')]
    for rel in md_files:
        path = ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding='utf-8')
        for lineno, line in enumerate(text.splitlines(), 1):
            for match in MD_LINK.finditer(line):
                raw_target = match.group(1).strip()
                if raw_target.startswith('<') and '>' in raw_target:
                    target = raw_target[1:raw_target.index('>')]
                else:
                    target = raw_target.split()[0] if raw_target else ''
                if not target or target.startswith(
                    ('http://', 'https://', 'mailto:', '#')
                ):
                    continue
                clean = target.split('#')[0]
                if not clean or '<' in clean or '>' in clean:
                    continue
                resolved = (path.parent / clean).resolve()
                if not resolved.exists():
                    errors.append(
                        f'Broken markdown link at {rel}:{lineno} '
                        f'-> {clean}'
                    )
    return len(md_files), errors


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

    n_md, md_errors = _markdown_link_errors(tracked)
    problems.extend(md_errors)

    if problems:
        print(f'FAILED with {len(problems)} issue(s):', flush=True)
        for item in problems:
            print(f'  - {item}', flush=True)
        return 1

    print(
        f'ALL CHECKS PASSED: {len(tracked)} tracked files scanned, '
        f'{len(py_files)} Python files parsed cleanly, '
        f'{n_md} Markdown files link-checked.',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
