# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-24
# @author yinlb
"""Verify, extract and preprocess the public PVOD v5 archive locally.

The ScienceDB V5 file-detail/download endpoints require an authenticated
session (anonymous file-info requests return PERMISSION NO ACCESS), so
downloading the 8 MB zip once from the official record page is done in a
browser by the user. This script automates everything after download:
SHA-256 and size verification, safe extraction into the configured raw
directory (never overwriting different existing files), and the audit
step that builds the 15-minute parquet cache and QC summary tables.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'config.yaml'
CHUNK_BYTES = 1024 * 1024


def _load_config(path: Path) -> dict:
    """Load YAML config and resolve path entries against repo root."""
    with Path(path).open(encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    for key, value in cfg['paths'].items():
        cfg['paths'][key] = (ROOT / value).resolve()
    return cfg


def _sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_zip(zip_path: Path, source: dict) -> None:
    """Raise ValueError unless file size and SHA-256 match PVOD V5."""
    size = zip_path.stat().st_size
    expected_size = int(source['size_bytes'])
    if size != expected_size:
        raise ValueError(
            f'Archive size mismatch for {zip_path}: got {size} bytes, '
            f'expected {expected_size} bytes. Expected version is '
            f"{source['version']} ({source['filename']})."
        )
    actual = _sha256(zip_path)
    expected = str(source['sha256'])
    if actual != expected:
        raise ValueError(
            f'SHA-256 mismatch for {zip_path}: got {actual}, '
            f'expected {expected}. File is not the verified V5 release.'
        )
    print(f'Archive verified: size={size}, sha256={actual}', flush=True)


def _safe_members(zf: zipfile.ZipFile) -> tuple[list, str]:
    """Filter safe members and find the archive's data directory prefix."""
    members = []
    for info in zf.infolist():
        pure = Path(info.filename)
        parts = pure.parts
        if pure.is_absolute() or '..' in parts or info.filename.startswith('/'):
            raise ValueError(f'Unsafe path in zip archive: {info.filename}')
        if info.is_dir():
            continue
        if '__MACOSX' in parts or pure.name in ('.DS_Store', 'Thumbs.db'):
            continue
        members.append(info)
    meta_members = [
        m for m in members if Path(m.filename).name == 'metadata.csv'
    ]
    if len(meta_members) != 1:
        raise ValueError(
            f'Expected exactly one metadata.csv in archive, '
            f'found {len(meta_members)}.'
        )
    meta_name = Path(meta_members[0].filename)
    prefix_parts = meta_name.parts[:-1]
    prefix = '/'.join(prefix_parts)
    if prefix:
        prefix += '/'
    return members, prefix


def _extract_verified(zip_path: Path, raw_dir: Path) -> list[Path]:
    """Extract data files under metadata's folder into raw_dir safely."""
    written = []
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        members, prefix = _safe_members(zf)
        for info in members:
            if not info.filename.startswith(prefix):
                continue
            rel_name = info.filename[len(prefix):]
            if not rel_name or '/' in rel_name or '\\' in rel_name:
                continue
            target = raw_dir / rel_name
            payload = zf.read(info)
            if target.exists():
                existing = hashlib.sha256(target.read_bytes()).hexdigest()
                if existing != hashlib.sha256(payload).hexdigest():
                    raise FileExistsError(
                        f'Target file already exists with different '
                        f'content and was not overwritten: {target}'
                    )
                continue
            target.write_bytes(payload)
            written.append(target)
            print(f'Extracted: {target}', flush=True)
    return written


def _print_download_guide(raw_zip: Path, source: dict) -> None:
    """Print exact official download instructions in English."""
    print('PVOD v5 archive not found locally.', flush=True)
    print(
        'ScienceDB file download requires web login (anonymous API '
        'returned PERMISSION NO ACCESS). Please download once manually:',
        flush=True,
    )
    print(f"  Official page : {source['landing_url']}", flush=True)
    print(f"  DOI           : {source['doi']}", flush=True)
    print(f"  Version       : {source['version']}", flush=True)
    print(f"  File name     : {source['filename']}", flush=True)
    print(f"  Size (bytes)  : {source['size_bytes']}", flush=True)
    print(f"  SHA-256       : {source['sha256']}", flush=True)
    print(f"  Data license  : {source['license']}", flush=True)
    print(f'  Save as       : {raw_zip}', flush=True)
    print(
        'Then rerun: python -X utf8 projects/pv_pvod_day_ahead/'
        'prepare_data.py',
        flush=True,
    )
    print(
        'Or pass your downloaded file directly: python -X utf8 '
        'projects/pv_pvod_day_ahead/prepare_data.py --zip <path-to-zip>',
        flush=True,
    )


def _run_audit(config_path: Path) -> None:
    """Run the sibling audit script to build parquet and QC tables."""
    audit_script = Path(__file__).with_name('audit_pvod.py')
    cmd = [
        sys.executable, '-B', '-X', 'utf8',
        str(audit_script), '--config', str(config_path),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    """Run verification, extraction and optional audit; return exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        '--zip', type=Path, default=None,
        help='Optional path to an already downloaded PVODdatasets_v1.0.zip',
    )
    parser.add_argument(
        '--skip-audit', action='store_true',
        help='Only verify and extract the raw CSV files; skip audit step',
    )
    args = parser.parse_args()

    start = time.monotonic()
    print('Program prepare_data.py started', flush=True)
    cfg = _load_config(args.config.resolve())
    source = cfg['data_source']
    raw_zip = Path(cfg['paths']['raw_zip'])
    raw_dir = Path(cfg['paths']['raw_dir'])
    meta_path = Path(cfg['paths']['metadata'])
    processed_path = Path(cfg['paths']['processed'])

    src_zip = args.zip.resolve() if args.zip is not None else raw_zip
    if not src_zip.is_file():
        _print_download_guide(raw_zip, source)
        return 2

    try:
        _verify_zip(src_zip, source)
        if src_zip != raw_zip and not raw_zip.exists():
            raw_zip.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_zip, raw_zip)
            print(f'Copied verified archive to {raw_zip}', flush=True)
        _extract_verified(src_zip, raw_dir)
        if not meta_path.is_file():
            raise FileNotFoundError(
                f'metadata.csv not found after extraction at {meta_path}.'
            )
        if not args.skip_audit:
            _run_audit(args.config.resolve())
    except (ValueError, FileExistsError, FileNotFoundError,
            zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        print(f'ERROR: {exc}', flush=True)
        return 1

    elapsed = time.monotonic() - start
    print(
        f'Program prepare_data.py finished in {elapsed:.1f}s; '
        f'raw_dir={raw_dir}; processed_parquet_exists='
        f'{processed_path.is_file()}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
