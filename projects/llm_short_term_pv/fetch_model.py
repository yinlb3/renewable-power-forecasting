# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Pure-stdlib downloader for Hugging Face model weights (no auto installs).

Downloads only the files needed to load and run a model in Transformers:
- .safetensors weight shards and weight index (skips duplicate .bin weights);
- .json / .jinja / .txt configuration and tokenizer files.

Features:
- Resumable .part streaming with HTTP Range and SHA-256 verification (LFS);
- Never overwrites an existing target file;
- Progress printed every ~10% per file and every 30s (flush=True);
- Circuit breaker: HTTP 401/403/404/429 or challenge pages stop the run
  immediately with no retries. Only transient network drops during large
  file streaming get at most --max-retries resume attempts;
- --list-only queries metadata and prints planned files and size.

Usage examples:
  python fetch_model.py --repo Qwen/Qwen3.5-4B --list-only
  python fetch_model.py --repo Qwen/Qwen3.5-4B --out-dir D:/models/Qwen3.5-4B
  python fetch_model.py --repo Qwen/Qwen3.5-4B --out-dir D:/models/Qwen3.5-4B \
      --endpoint https://hf-mirror.com
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

USER_AGENT = 'renewable-power-forecasting-model-fetcher'
TEXT_EXTS = ('.json', '.jinja', '.txt')
CHUNK_BYTES = 1024 * 1024


class FetchBlockedError(RuntimeError):
    """Raised when a server blocks, rate-limits or requires auth (no retry)."""


def _http_json(url: str, timeout_s: int) -> dict | list:
    """GET a JSON endpoint once; raise FetchBlockedError on 401/403/429."""
    hdrs = {'User-Agent': USER_AGENT, 'Accept': 'application/json'}
    req = Request(url, headers=hdrs)
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode('utf-8')
            return json.loads(raw)
    except HTTPError as exc:
        if exc.code in (401, 403, 404, 429):
            raise FetchBlockedError(
                f'HTTP {exc.code} from {url} (no retry)'
            ) from exc
        raise RuntimeError(f'HTTP {exc.code} fetching {url}') from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f'Network error for {url}: {exc}') from exc


def _fetch_repo_tree(repo: str, endpoint: str, timeout_s: int) -> list[dict]:
    """
    Query Hugging Face model tree API for repository files.

    Args:
        repo (str): Model repository id such as 'Qwen/Qwen3.5-4B'.
        endpoint (str): Base URL such as 'https://huggingface.co'.
        timeout_s (int): Per-request timeout in seconds.

    Returns:
        list[dict]: File entries with path, size and optional lfs sha256.
    """
    base = endpoint.rstrip('/')
    url = f'{base}/api/models/{repo}/tree/main?recursive=true'
    data = _http_json(url, timeout_s)
    if not isinstance(data, list):
        raise RuntimeError(f'Unexpected tree API payload for {repo}')
    out = []
    for item in data:
        if item.get('type') != 'file':
            continue
        lfs = item.get('lfs') or {}
        sha = lfs.get('oid') if isinstance(lfs, dict) else None
        size = int(item.get('size') or lfs.get('size') or 0)
        out.append({'path': item['path'], 'size': size, 'sha256': sha})
    return out


def _select_needed_files(tree: list[dict]) -> list[dict]:
    """
    Keep safetensors weights and config files; skip duplicate .bin weights.

    Args:
        tree (list[dict]): All repo file metadata entries.

    Returns:
        list[dict]: Sorted list of selected file entries.
    """
    safes = [e for e in tree if e['path'].endswith('.safetensors')]
    top_safes = [
        e for e in safes if '/' not in e['path']
        and not e['path'].startswith('consolidated')
    ]
    chosen = top_safes if top_safes else safes
    if not chosen:
        raise RuntimeError('No .safetensors weights found in repository.')
    chosen_paths = {w['path'] for w in chosen}
    selected = list(chosen)
    for e in tree:
        p = e['path']
        name = Path(p).name
        if p in chosen_paths or '/' in p:
            continue
        if name.endswith('.safetensors.index.json'):
            selected.append(e)
        elif p.endswith(TEXT_EXTS) and not name.startswith('README'):
            selected.append(e)
    return sorted(selected, key=lambda x: x['path'])


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file in 4 MiB chunks."""
    h = hashlib.sha256()
    with path.open('rb') as fh:
        while True:
            chunk = fh.read(4 * CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _stream_once(url: str, part_path: Path, exp_size: int,
                 timeout_s: int) -> None:
    """Stream URL once into .part file (resuming if .part has bytes)."""
    offset = part_path.stat().st_size if part_path.exists() else 0
    if exp_size > 0 and offset > exp_size:
        raise RuntimeError(f'.part larger than target: {part_path.name}')
    headers = {'User-Agent': USER_AGENT}
    if offset > 0:
        headers['Range'] = f'bytes={offset}-'
    req = Request(url, headers=headers)
    try:
        resp = urlopen(req, timeout=timeout_s)
    except HTTPError as exc:
        if exc.code in (401, 403, 404, 429):
            raise FetchBlockedError(
                f'HTTP {exc.code} on download (no retry)'
            ) from exc
        raise RuntimeError(f'HTTP {exc.code} starting download') from exc

    with resp:
        status = getattr(resp, 'status', 200)
        mode = 'ab' if (offset > 0 and status == 206) else 'wb'
        pos = offset if mode == 'ab' else 0
        next_pct = 10
        last_t = time.time()
        with part_path.open(mode) as fh:
            while True:
                chunk = resp.read(CHUNK_BYTES)
                if not chunk:
                    break
                fh.write(chunk)
                pos += len(chunk)
                now = time.time()
                if exp_size > 0 and pos * 100 >= next_pct * exp_size:
                    pct = int(pos * 100 // exp_size)
                    gb_p = pos / 1e9
                    gb_e = exp_size / 1e9
                    print(
                        f'    progress {pct}% ({gb_p:.2f}/{gb_e:.2f} GB)',
                        flush=True,
                    )
                    next_pct = (pct // 10 + 1) * 10
                    last_t = now
                elif now - last_t >= 30.0:
                    msg = f'    downloaded {pos / 1e9:.2f} GB so far'
                    print(msg, flush=True)
                    last_t = now
    got_size = part_path.stat().st_size
    if exp_size > 0 and got_size != exp_size:
        raise RuntimeError(f'Incomplete download: {got_size}/{exp_size} bytes')


def _download_one(entry: dict, endpoint: str, repo: str, out_dir: Path,
                 timeout_s: int, max_retries: int) -> str:
    """
    Download one file with integrity check; never overwrite target.

    Returns status string ('skipped_existing' or 'downloaded').
    """
    rel_path = entry['path']
    dest = out_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    exp_size = int(entry['size'])
    exp_sha = entry.get('sha256')

    if dest.exists():
        if exp_size > 0 and dest.stat().st_size != exp_size:
            raise RuntimeError(f'Existing file size mismatch: {dest}')
        print(f'  [skip] already exists: {rel_path}', flush=True)
        return 'skipped_existing'

    base = endpoint.rstrip('/')
    url = f'{base}/{repo}/resolve/main/{rel_path}'
    part = dest.with_name(dest.name + '.part')
    attempt = 0
    while True:
        try:
            print(f'  [get] {rel_path} ({exp_size / 1e9:.2f} GB)', flush=True)
            _stream_once(url, part, exp_size, timeout_s)
            if exp_sha:
                print(f'    verifying sha256 for {rel_path}', flush=True)
                if _sha256_file(part).lower() != str(exp_sha).lower():
                    raise RuntimeError(f'SHA-256 mismatch for {rel_path}')
            if dest.exists():
                raise FileExistsError(f'Target appeared during run: {dest}')
            part.rename(dest)
            print(f'  [ok] {rel_path}', flush=True)
            return 'downloaded'
        except FetchBlockedError:
            raise
        except (RuntimeError, URLError, TimeoutError, OSError) as exc:
            attempt += 1
            if attempt > max_retries:
                raise RuntimeError(
                    f'Failed on {rel_path} after {max_retries} resumes: {exc}'
                ) from exc
            wait_s = 10 * attempt
            print(
                f'    resume {attempt}/{max_retries} on {rel_path} '
                f'in {wait_s}s ({exc})',
                flush=True,
            )
            time.sleep(wait_s)


def main() -> int:
    """Parse CLI arguments and download or list model files."""
    parser = argparse.ArgumentParser(
        description='Pure-stdlib HF downloader (safetensors + configs).'
    )
    parser.add_argument(
        '--repo', type=str, default='Qwen/Qwen3.5-4B', help='HF repo id.'
    )
    parser.add_argument(
        '--out-dir', type=Path, default=None,
        help='Target dir (default: ./local_models/<repo_name>).',
    )
    parser.add_argument(
        '--endpoint', type=str, default='https://huggingface.co',
        help='HF base URL (default official; mirror URL also allowed).',
    )
    parser.add_argument(
        '--timeout-s', type=int, default=120, help='Stream timeout seconds.'
    )
    parser.add_argument(
        '--max-retries', type=int, default=2,
        help='Max resume retries for transient network drops only.',
    )
    parser.add_argument(
        '--list-only', action='store_true',
        help='Only print planned files and sizes; download nothing.',
    )
    args = parser.parse_args()

    default_dir = Path.cwd() / 'local_models' / args.repo.split('/')[-1]
    out_dir = args.out_dir or default_dir
    try:
        tree = _fetch_repo_tree(args.repo, args.endpoint, 30)
        selected = _select_needed_files(tree)
    except FetchBlockedError as exc:
        print(f'STOPPED by server policy/rate-limit: {exc}', flush=True)
        return 2
    except Exception as exc:
        print(f'Failed to query repository metadata: {exc}', flush=True)
        return 1

    total_gb = sum(e['size'] for e in selected) / 1e9
    print(f'Repository: {args.repo} via {args.endpoint}', flush=True)
    msg = f'Selected {len(selected)} files, total ~{total_gb:.2f} GB'
    print(msg, flush=True)
    for e in selected:
        print(f'  {e["path"]:50s} {e["size"] / 1e9:.3f} GB', flush=True)
    if args.list_only:
        print('List-only mode: no files downloaded.', flush=True)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    try:
        for idx, entry in enumerate(selected, 1):
            print(f'[{idx}/{len(selected)}] {entry["path"]}', flush=True)
            st = _download_one(
                entry, args.endpoint, args.repo, out_dir,
                int(args.timeout_s), int(args.max_retries),
            )
            summary.append({'path': entry['path'], 'status': st})
    except FetchBlockedError as exc:
        print(f'STOPPED (auth / rate limit / blocked): {exc}', flush=True)
        return 2
    except Exception as exc:
        print(f'Download stopped with error: {exc}', flush=True)
        return 1

    manifest = out_dir / 'download_manifest.json'
    with manifest.open('w', encoding='utf-8') as fh:
        json.dump({'repo': args.repo, 'files': summary}, fh, indent=2)
    print(f'All selected files ready in {out_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
