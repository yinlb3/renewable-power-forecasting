# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-24
# @author yinlb
"""Download pinned author-case wheels and build a patched local vendor tree.

The 2021 PVOD author case pins pvlib 0.8.1 / pysolar 0.9 / pytz, while the
project environment uses numpy 2 and pandas 3. This tool never installs or
uninstalls packages into an environment:

- ``download`` only runs ``python -m pip download --no-deps`` into a folder
  so the wheels can be moved to an offline machine.
- ``patch`` unpacks local wheel files in memory, applies compatibility-only
  text edits with exact occurrence assertions, and writes into a vendor
  directory without ever overwriting different existing files. It can also
  compare the result with an existing vendor tree byte-for-byte.

Only the ignored local vendor directory is used at runtime; third-party
sources are never committed to Git.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

PINNED_SPECS = ['pvlib==0.8.1', 'pysolar==0.9', 'pytz==2026.6']
PACKAGE_NAMES = ('pvlib', 'pysolar', 'pytz')
REPLACEMENTS = [
    ('pvlib/pvsystem.py', 'np.Inf', 'np.inf', 2),
    ('pvlib/singlediode.py', 'np.Inf', 'np.inf', 4),
    ('pvlib/iotools/surfrad.py', 'np.NaN', 'np.nan', 1),
    ('pvlib/iotools/srml.py', 'np.NaN', 'np.nan', 1),
    (
        'pvlib/solarposition.py',
        "time.astype(np.int64)/10**9",
        "time.as_unit('ns').astype(np.int64)/10**9",
        2,
    ),
    (
        'pvlib/solarposition.py',
        "utcday.astype(np.int64)/10**9",
        "utcday.as_unit('ns').astype(np.int64)/10**9",
        1,
    ),
]


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _find_wheels(wheels_dir: Path) -> list[Path]:
    """Return the exact wheel files required by PINNED_SPECS."""
    wheels = []
    for spec in PINNED_SPECS:
        name, version = spec.split('==')
        matches = sorted(wheels_dir.glob(f'{name}-{version}-*.whl'))
        if len(matches) != 1:
            raise FileNotFoundError(
                f'Expected one wheel for {spec} in {wheels_dir}, '
                f'found {len(matches)}'
            )
        wheels.append(matches[0])
    return wheels


def _cmd_download(dest: Path) -> int:
    """Download pinned wheels without dependencies or installation."""
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, '-m', 'pip', 'download',
        '--no-deps', '--only-binary=:all:',
        '--dest', str(dest), *PINNED_SPECS,
    ]
    print('Running:', ' '.join(cmd), flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        return int(proc.returncode)
    for wheel in _find_wheels(dest):
        print(f'wheel={wheel.name} bytes={wheel.stat().st_size} '
              f'sha256={_sha256(wheel)}', flush=True)
    return 0


def _extract_patched_bytes(wheels: list[Path]) -> dict[str, bytes]:
    """Read wheel members in memory and apply text patches to pvlib."""
    files: dict[str, bytes] = {}
    for wheel in wheels:
        print(f'Reading {wheel.name}', flush=True)
        with zipfile.ZipFile(wheel, 'r') as zf:
            for info in zf.infolist():
                rel = Path(info.filename)
                parts = rel.parts
                if (
                    rel.is_absolute() or '..' in parts
                    or info.filename.startswith('/') or info.is_dir()
                    or '__pycache__' in parts or rel.suffix in ('.pyc', '.pyi')
                ):
                    continue
                if parts[0] not in PACKAGE_NAMES and not (
                    parts[0].endswith('.dist-info')
                ):
                    continue
                files[rel.as_posix()] = zf.read(info)
    by_file: dict[str, list] = {}
    for item in REPLACEMENTS:
        by_file.setdefault(item[0], []).append(item)
    for rel, items in sorted(by_file.items()):
        if rel not in files:
            raise FileNotFoundError(f'Missing patch target in wheels: {rel}')
        text = files[rel].decode('utf-8')
        for _, old, new, expected in items:
            old_n = text.count(old)
            new_n = text.count(new)
            if old_n == expected:
                text = text.replace(old, new)
            elif old_n == 0 and new_n >= expected:
                print(f'Already patched: {rel} ({new})', flush=True)
            else:
                raise ValueError(
                    f'Unexpected patch state in {rel}: {old} count='
                    f'{old_n}, {new} count={new_n}, expected={expected}'
                )
        files[rel] = text.encode('utf-8')
        print(f'Patched {rel}', flush=True)
    return files


def _write_new_files(files: dict[str, bytes],
                     dst: Path) -> tuple[int, int]:
    """Write only missing files into dst; never touch existing files."""
    copied, skipped = 0, 0
    for rel, payload in sorted(files.items()):
        target = dst / rel
        if target.exists():
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        copied += 1
    return copied, skipped


def _compare_trees(patched: Path, reference: Path) -> list[str]:
    """Compare .py files of vendored packages between two trees."""
    problems: list[str] = []
    for pkg in PACKAGE_NAMES:
        ref_dir = reference / pkg
        new_dir = patched / pkg
        if not ref_dir.is_dir():
            problems.append(f'Missing reference dir: {ref_dir}')
            continue
        ref_files = {
            p.relative_to(ref_dir): p
            for p in ref_dir.rglob('*.py')
            if '__pycache__' not in p.parts
        }
        new_files = {
            p.relative_to(new_dir): p
            for p in new_dir.rglob('*.py')
            if '__pycache__' not in p.parts
        }
        for rel in sorted(set(ref_files) - set(new_files)):
            problems.append(f'Missing in new vendor: {pkg}/{rel}')
        for rel in sorted(set(new_files) - set(ref_files)):
            problems.append(f'Extra in new vendor: {pkg}/{rel}')
        for rel in sorted(set(ref_files) & set(new_files)):
            old_txt = ref_files[rel].read_text(encoding='utf-8-sig')
            new_txt = new_files[rel].read_text(encoding='utf-8-sig')
            if old_txt != new_txt:
                problems.append(f'Content differs: {pkg}/{rel}')
    return problems


def _cmd_patch(wheels_dir: Path, out: Path,
               check_against: Path | None) -> int:
    """Build a patched vendor tree offline from local wheels."""
    wheels = _find_wheels(wheels_dir)
    files = _extract_patched_bytes(wheels)
    out.mkdir(parents=True, exist_ok=True)
    copied, skipped = _write_new_files(files, out.resolve())
    print(
        f'Vendor build done: out={out.resolve()} copied={copied} '
        f'skipped_existing={skipped}',
        flush=True,
    )
    if check_against is not None:
        problems = _compare_trees(out.resolve(), check_against.resolve())
        if problems:
            print(f'COMPARE FAILED ({len(problems)}):', flush=True)
            for item in problems[:30]:
                print(f'  - {item}', flush=True)
            return 1
        print('COMPARE PASSED: all .py files identical to reference.',
              flush=True)
    return 0


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    dl = sub.add_parser(
        'download', help='Download pinned wheels without installing them'
    )
    dl.add_argument('--dest', type=Path, required=True)
    pt = sub.add_parser(
        'patch', help='Build patched local vendor from local wheels'
    )
    pt.add_argument('--wheels-dir', type=Path, required=True)
    pt.add_argument('--out', type=Path, required=True)
    pt.add_argument('--check-against', type=Path, default=None)
    args = parser.parse_args()
    if args.command == 'download':
        return _cmd_download(args.dest.resolve())
    return _cmd_patch(
        args.wheels_dir.resolve(), args.out.resolve(), args.check_against
    )


if __name__ == '__main__':
    sys.exit(main())
