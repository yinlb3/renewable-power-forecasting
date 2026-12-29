# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-30
# @author yinlb
"""Model weight downloader using native curl.exe with HF metadata checks.

Downloads only files needed to load a model in Transformers:
- .safetensors weight shards and weight index (skips duplicate .bin weights);
- .json / .jinja / .txt configuration and tokenizer files.

Download engine modeled on llama-deploy-kit's proven curl downloader:
- Native `curl.exe --progress-bar -L -C -` streaming directly to <name>.part;
- Official huggingface.co endpoint by default; --mirror switches to a
  mirror (e.g. --mirror hf-mirror) with official fallback on retries;
- GGUF excluded by default; --gguf-only downloads only GGUF files (with
  optional --pattern filters such as "*Q4_K_M*.gguf");
- Pre-download HEAD check: verified complete files are skipped with a
  notice, sized-but-unfinished or resumable .part files are resumed, and
  full-size .part files are hash-checked and renamed without re-download;
- Short connect timeout plus stall-speed abort so a dead connection is
  dropped and resumed instead of hanging silently for minutes;
- Never overwrites an existing target file; exact size and LFS SHA-256 checks;
- Circuit breaker: HTTP 401/403/429 stop immediately with exit code 2.

Usage examples:
  python fetch_model.py --repo Qwen/Qwen3.5-4B --list-only
  python fetch_model.py --repo Qwen/Qwen3.5-4B --mirror hf-mirror \
      --out-dir D:/models/Qwen3.5-4B
  python fetch_model.py --repo Qwen/Qwen3.5-4B --out-dir D:/models/Qwen3.5-4B \
      --max-retries 20 --stall-seconds 45
  python fetch_model.py --repo unsloth/Qwen3.5-4B-GGUF --gguf-only \
      --pattern "*Q4_K_M*.gguf" --out-dir D:/models/Qwen3.5-4B-GGUF
  python fetch_model.py --repo Qwen/Qwen3.5-2B --endpoint modelscope \
      --out-dir D:/models/Qwen3.5-2B
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, getproxies, urlopen

USER_AGENT = 'renewable-power-forecasting-model-fetcher'
TEXT_EXTS = ('.json', '.jinja', '.txt')
PRESET_ENDPOINTS = {
    'hf': 'https://huggingface.co',
    'hf-mirror': 'https://hf-mirror.com',
    'modelscope': 'https://www.modelscope.cn',
}
DEFAULT_ENDPOINTS = (PRESET_ENDPOINTS['hf'],)
MIRRORS = {'hf-mirror': PRESET_ENDPOINTS['hf-mirror']}


def _resolve_endpoints(endpoint: str, mirror: str) -> list[str]:
    """Build endpoint priority list: --endpoint > --mirror > official.

    --endpoint accepts a URL or a preset name: hf, hf-mirror, modelscope.
    """
    if endpoint:
        ep = endpoint.strip()
        key = ep.lower()
        if key in PRESET_ENDPOINTS:
            base = PRESET_ENDPOINTS[key]
            if key == 'hf-mirror':
                return [base, DEFAULT_ENDPOINTS[0]]
            return [base]
        if ep.startswith(('http://', 'https://')):
            return [ep.rstrip('/')]
        raise RuntimeError(f'Unknown endpoint name or URL: {endpoint}')
    if mirror:
        key = mirror.strip().lower()
        m_base = PRESET_ENDPOINTS.get(key, mirror.rstrip('/'))
        if not m_base.startswith(('http://', 'https://')):
            raise RuntimeError(f'Unknown mirror name or URL: {mirror}')
        if key == 'modelscope':
            return [m_base]
        return [m_base, DEFAULT_ENDPOINTS[0]]
    return list(DEFAULT_ENDPOINTS)


def _endpoint_source(endpoints: list[str]) -> str:
    """Detect repository protocol from the selected endpoint URL."""
    base = (endpoints[0] if endpoints else '').lower()
    return 'modelscope' if 'modelscope.cn' in base else 'hf'


class FetchBlockedError(RuntimeError):
    """Raised when a server blocks, rate-limits or requires auth (no retry)."""


def _http_json(url: str, timeout_s: int):
    """GET a JSON endpoint once; raise FetchBlockedError on 401/403/429."""
    hdrs = {'User-Agent': USER_AGENT, 'Accept': 'application/json'}
    req = Request(url, headers=hdrs)
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except HTTPError as exc:
        if exc.code in (401, 403, 404, 429):
            raise FetchBlockedError(
                f'HTTP {exc.code} from {url} (no retry)'
            ) from exc
        raise RuntimeError(f'HTTP {exc.code} fetching {url}') from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f'Network error for {url}: {exc}') from exc


def _fetch_repo_tree(repo: str, endpoints: list[str],
                     timeout_s: int) -> list[dict]:
    """Query repository file tree from the first reachable metadata endpoint."""
    bases = list(endpoints) if endpoints else list(DEFAULT_ENDPOINTS)
    last_err = None
    for base in bases:
        url = f'{base.rstrip("/")}/api/models/{repo}/tree/main?recursive=true'
        try:
            data = _http_json(url, timeout_s)
            if not isinstance(data, list):
                raise RuntimeError(f'Unexpected tree payload for {repo}')
            out = []
            for item in data:
                if item.get('type') != 'file':
                    continue
                lfs = item.get('lfs') or {}
                sha = lfs.get('oid') if isinstance(lfs, dict) else None
                size = int(item.get('size') or lfs.get('size') or 0)
                out.append({
                    'path': item['path'],
                    'size': size,
                    'sha256': sha,
                })
            print(f'Metadata source: {base} ({len(out)} files)', flush=True)
            return out
        except FetchBlockedError:
            raise
        except Exception as exc:
            last_err = exc
            print(f'Metadata endpoint {base} failed ({exc})', flush=True)
    raise RuntimeError(f'All metadata endpoints failed: {last_err}')


def _fetch_modelscope_tree(repo: str, endpoints: list[str],
                           timeout_s: int) -> list[dict]:
    """Query a ModelScope repo file list with per-file SHA-256 values."""
    bases = (list(endpoints) if endpoints
             else [PRESET_ENDPOINTS['modelscope']])
    last_err = None
    for base in bases:
        url = (
            f'{base.rstrip("/")}/api/v1/models/{repo}'
            '/repo/files?Recursive=true'
        )
        try:
            data = _http_json(url, timeout_s)
            files = (data.get('Data') or {}).get('Files')
            if not isinstance(files, list):
                raise RuntimeError(f'Unexpected file list for {repo}')
            out = []
            for item in files:
                rel = item.get('Path') or item.get('Name') or ''
                if not rel:
                    continue
                out.append({
                    'path': rel,
                    'size': int(item.get('Size') or 0),
                    'sha256': item.get('Sha256'),
                })
            print(f'Metadata source: {base} ({len(out)} files)', flush=True)
            return out
        except FetchBlockedError:
            raise
        except Exception as exc:
            last_err = exc
            print(f'Metadata endpoint {base} failed ({exc})', flush=True)
    raise RuntimeError(f'All metadata endpoints failed: {last_err}')


def _match_any(rel_path: str, patterns: list[str]) -> bool:
    """Return True if path matches any case-insensitive substring or glob."""
    name = Path(rel_path).name.lower()
    low = rel_path.lower()
    for pat in patterns:
        p_low = pat.lower()
        if '*' in p_low or '?' in p_low:
            if fnmatch.fnmatch(low, p_low) or fnmatch.fnmatch(name, p_low):
                return True
        elif p_low in low:
            return True
    return False


def _filter_preset(entries: list[dict], patterns: list[str] | None,
                   excludes: list[str] | None) -> list[dict]:
    """Apply --pattern (weights only) and --exclude to preset entries."""
    pats = list(patterns or [])
    excl = list(excludes or [])
    out = []
    for e in entries:
        p = e['path']
        if excl and _match_any(p, excl):
            continue
        is_weight = p.endswith(('.safetensors', '.gguf'))
        if pats and is_weight and not _match_any(p, pats):
            continue
        out.append(dict(e))
    if not out:
        raise RuntimeError('No preset files matched the given filters.')
    return out


def _select_needed_files(tree: list[dict], include_gguf: bool = False,
                         gguf_only: bool = False,
                         patterns: list[str] | None = None,
                         excludes: list[str] | None = None) -> list[dict]:
    """Keep selected top-level weights plus config/tokenizer files."""
    pats = list(patterns or [])
    excl = list(excludes or [])
    safes = [e for e in tree if e['path'].endswith('.safetensors')]
    top_safes = [
        e for e in safes if '/' not in e['path']
        and not e['path'].startswith('consolidated')
    ]
    top_ggufs = [
        e for e in tree
        if e['path'].endswith('.gguf') and '/' not in e['path']
    ]
    if gguf_only:
        pool = top_ggufs
    else:
        base_safes = top_safes if top_safes else safes
        pool = list(base_safes)
        if include_gguf or pats:
            pool += top_ggufs
    chosen = []
    for e in pool:
        p = e['path']
        if excl and _match_any(p, excl):
            continue
        if pats and not _match_any(p, pats):
            continue
        chosen.append(e)
    if not chosen:
        raise RuntimeError('No weight files matched the selection options.')
    chosen_paths = {w['path'] for w in chosen}
    selected = list(chosen)
    if not gguf_only:
        for e in tree:
            p = e['path']
            name = Path(p).name
            if p in chosen_paths or '/' in p:
                continue
            if excl and _match_any(p, excl):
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
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _clean_etag(raw: str) -> str:
    """Strip weak prefix and surrounding quotes from an ETag header."""
    tag = raw.strip()
    if tag.startswith('W/'):
        tag = tag[2:].strip()
    return tag.strip('"')


def _is_hex(s: str, n: int) -> bool:
    """Return True when s is an n-character hexadecimal string."""
    return len(s) == n and all(c in '0123456789abcdefABCDEF' for c in s)


def _head_remote(repo: str, rel_path: str, endpoints: list[str],
                 timeout_s: int) -> dict:
    """Fetch size and ETag via one HTTP HEAD (redirect-following)."""
    for base in endpoints[:2]:
        root = base.rstrip('/')
        url = f'{root}/{repo}/resolve/main/{rel_path}'
        req = Request(url, method='HEAD', headers={'User-Agent': USER_AGENT})
        try:
            with urlopen(req, timeout=timeout_s) as resp:
                cl = resp.headers.get('Content-Length')
                size = int(cl) if cl and cl.isdigit() else 0
                etag = _clean_etag(resp.headers.get('ETag') or '')
                return {'size': size, 'etag': etag}
        except HTTPError as exc:
            print(f'    HEAD HTTP {exc.code} on {base}: {rel_path}', flush=True)
            if exc.code == 429:
                # Do not hammer a rate-limiting mirror with more requests.
                break
        except Exception as exc:
            print(f'    HEAD failed on {base} ({exc})', flush=True)
    return {'size': 0, 'etag': ''}


def _git_blob_sha1(path: Path) -> str:
    """Compute git blob SHA-1 (40-char non-LFS ETag on Hugging Face)."""
    h = hashlib.sha1()
    h.update(f'blob {path.stat().st_size}\0'.encode('ascii'))
    with path.open('rb') as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_integrity(path: Path, remote_size: int, etag: str,
                     exp_sha: str | None) -> tuple[bool, str]:
    """Verify a local file against remote size plus ETag/SHA-256 hash."""
    size = path.stat().st_size
    if remote_size > 0 and size != remote_size:
        return False, f'size {size} != remote {remote_size}'
    sha_exp = exp_sha if exp_sha and _is_hex(exp_sha, 64) else ''
    if not sha_exp and _is_hex(etag, 64):
        sha_exp = etag
    if sha_exp:
        got = _sha256_file(path)
        if got.lower() == sha_exp.lower():
            return True, 'sha256 verified'
        return False, f'sha256 mismatch ({got[:12]} != {sha_exp[:12]})'
    if _is_hex(etag, 40):
        got = _git_blob_sha1(path)
        if got.lower() == etag.lower():
            return True, 'git-blob sha1 verified'
        return False, f'blob sha1 mismatch ({got[:12]} != {etag[:12]})'
    if remote_size > 0:
        return True, 'size match (ETag is not a content hash)'
    return True, 'present (remote size/hash unavailable)'


def _proxy_env(use_proxy: bool) -> dict:
    """Build subprocess env passing OS/system proxy to curl.exe explicitly.

    Python urllib reads Windows registry proxy automatically while curl.exe
    only reads HTTP_PROXY/HTTPS_PROXY env vars; bridge them here.
    """
    env = os.environ.copy()
    for k in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
        env.pop(k, None)
    if use_proxy:
        prox = getproxies()
        hp = prox.get('https') or prox.get('http')
        if hp:
            env['HTTPS_PROXY'] = hp
            env['https_proxy'] = hp
            p_http = prox.get('http') or hp
            env['HTTP_PROXY'] = p_http
            env['http_proxy'] = p_http
    env['NO_PROXY'] = env.get('NO_PROXY', 'localhost,127.0.0.1')
    env['no_proxy'] = env['NO_PROXY']
    return env


def _curl_download_once(curl_exe: str, url: str, part_path: Path,
                        connect_timeout: int, stall_seconds: int,
                        use_proxy: bool) -> tuple:
    """Run native curl.exe once; return (exit_code, http_code)."""
    cmd = [
        curl_exe, '--fail', '--location', '-C', '-',
        '--connect-timeout', str(connect_timeout),
        '--retry', '0', '--progress-bar',
        '--write-out', '\n%{http_code}',
        '-o', str(part_path), url,
    ]
    if stall_seconds > 0:
        extra = ['--speed-limit', '1024']
        extra += ['--speed-time', str(stall_seconds)]
        cmd[5:5] = extra
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=None, text=True,
        encoding='utf-8', errors='replace', check=False,
        env=_proxy_env(use_proxy),
    )
    out_text = (proc.stdout or '').strip()
    last_line = out_text.splitlines()[-1].strip() if out_text else ''
    try:
        code = int(last_line)
    except ValueError:
        code = 0
    return proc.returncode, code


def _preset_qwen35_4b() -> list[dict]:
    """Verified 11-file manifest for Qwen/Qwen3.5-4B (zero API requests)."""
    names = [
        'chat_template.jinja', 'config.json', 'merges.txt',
        'model.safetensors-00001-of-00002.safetensors',
        'model.safetensors-00002-of-00002.safetensors',
        'model.safetensors.index.json', 'preprocessor_config.json',
        'tokenizer.json', 'tokenizer_config.json',
        'video_preprocessor_config.json', 'vocab.json',
    ]
    return [{'path': n, 'size': 0, 'sha256': None} for n in sorted(names)]


def _verify_and_move(part: Path, dest: Path, exp_size: int, exp_sha) -> None:
    """Verify size and SHA-256, then move .part without overwrite."""
    got_size = part.stat().st_size
    if exp_size > 0 and got_size != exp_size:
        msg = f'Size mismatch: got {got_size}, expected {exp_size}'
        raise RuntimeError(msg)
    if exp_sha:
        print('    verifying sha256 ...', flush=True)
        got_sha = _sha256_file(part)
        if got_sha.lower() != str(exp_sha).lower():
            sfx = f'.bad.{int(time.time())}'
            part.rename(part.with_name(part.name + sfx))
            raise RuntimeError('SHA-256 mismatch (moved .part aside)')
    if dest.exists():
        raise FileExistsError(f'Target appeared during download: {dest}')
    part.rename(dest)


def _download_one(entry: dict, endpoints: list[str], repo: str, out_dir: Path,
                  curl_exe: str, connect_timeout: int, stall_seconds: int,
                  max_retries: int, use_proxy: bool = True,
                  check_head: bool = True,
                  timeout_s: int = 30, source: str = 'hf') -> str:
    """Download one file with HEAD check, .part resume and failover."""
    rel_path = entry['path']
    dest = out_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    exp_size = int(entry['size'])
    exp_sha = entry.get('sha256')

    # 1. Probe remote size and ETag once per file for integrity checks.
    head = {'size': 0, 'etag': ''}
    if check_head:
        head = _head_remote(repo, rel_path, endpoints, timeout_s)
    remote_size = exp_size if exp_size > 0 else int(head['size'])
    head_etag = str(head['etag'])
    verify_sha = exp_sha if exp_sha else (
        head_etag if _is_hex(head_etag, 64) else None
    )

    # 2. Completed destination: verify and skip without touching it.
    if dest.exists():
        ok, reason = _check_integrity(
            dest, remote_size, head_etag, exp_sha
        )
        if ok:
            mb = dest.stat().st_size / 1e6
            print(f'  [skip] complete, no download needed: {rel_path} '
                  f'({mb:.1f} MB, {reason})', flush=True)
            return 'skipped_complete'
        raise RuntimeError(
            f'Existing file failed check and was left untouched: {dest} '
            f'({reason}). Move it away manually and re-run.'
        )

    # 3. Partial .part: resume, or verify and finalize if already full size.
    part = dest.with_name(dest.name + '.part')
    if part.is_file() and part.stat().st_size > 0:
        p_size = part.stat().st_size
        p_mb = p_size / 1e6
        if remote_size > 0 and p_size == remote_size:
            ok, reason = _check_integrity(
                part, remote_size, head_etag, exp_sha
            )
            if ok:
                _verify_and_move(part, dest, remote_size, verify_sha)
                print(f'  [ok] .part complete, verified and renamed '
                      f'without download: {rel_path} ({p_mb:.1f} MB)',
                      flush=True)
                return 'completed_from_part'
            raise RuntimeError(
                f'.part has full size but failed check (left untouched): '
                f'{part} ({reason}). Move it away manually and re-run.'
            )
        if remote_size > 0 and p_size > remote_size:
            raise RuntimeError(
                f'.part is larger than remote and left untouched: {part} '
                f'({p_size} > {remote_size}). Move it away manually.'
            )
        if remote_size > 0:
            r_mb = remote_size / 1e6
            print(f'  [resume] partial .part detected: {p_mb:.1f} / '
                  f'{r_mb:.1f} MB on disk; resuming', flush=True)
        else:
            print(f'  [resume] partial .part detected: {p_mb:.1f} MB on '
                  f'disk; resuming', flush=True)
    max_attempts = max(int(max_retries), 0) + 1
    last_msg = ''
    for attempt in range(1, max_attempts + 1):
        base = endpoints[(attempt - 1) % len(endpoints)].rstrip('/')
        if source == 'modelscope':
            url = f'{base}/{repo}/resolve/master/{rel_path}'
        else:
            url = f'{base}/{repo}/resolve/main/{rel_path}'
        done_mb = part.stat().st_size / 1e6 if part.exists() else 0.0
        print(
            f'  [try {attempt}/{max_attempts}] {rel_path} from {base} '
            f'(already on disk: {done_mb:.1f} MB)',
            flush=True,
        )
        rc, http_code = _curl_download_once(
            curl_exe, url, part, connect_timeout, stall_seconds, use_proxy
        )
        if http_code in (401, 403, 429):
            raise FetchBlockedError(f'HTTP {http_code} (no retry).')
        complete = rc == 0 and http_code in (200, 206) and part.is_file()
        if complete:
            try:
                _verify_and_move(part, dest, remote_size, verify_sha)
                mb = dest.stat().st_size / 1e6
                print(f'  [ok] {rel_path} ({mb:.1f} MB)', flush=True)
                return 'downloaded'
            except RuntimeError as exc:
                last_msg = str(exc)
                print(f'    verify error: {last_msg}', flush=True)
        else:
            got_mb = part.stat().st_size / 1e6 if part.exists() else 0.0
            last_msg = f'rc={rc} HTTP {http_code}, partial {got_mb:.1f} MB'
            print(f'    partial: {last_msg}; resuming next', flush=True)
        if attempt < max_attempts:
            wait_s = min(5 + 2 * attempt, 30)
            print(f'    resume wait {wait_s}s...', flush=True)
            time.sleep(wait_s)
    msg = f'Failed on {rel_path} after {max_attempts} tries: {last_msg}'
    raise RuntimeError(msg)


def main() -> int:
    """Parse CLI arguments and download or list model files."""
    parser = argparse.ArgumentParser(
        description='curl-based HF model downloader (native progress bar).'
    )
    parser.add_argument(
        '--repo', type=str, default='Qwen/Qwen3.5-4B', help='HF repo id.'
    )
    parser.add_argument(
        '--out-dir', type=Path, default=None,
        help='Target dir (default: ./local_models/<repo_name>).',
    )
    parser.add_argument(
        '--endpoint', type=str, default='',
        help='Source URL or preset name: hf, hf-mirror, modelscope; '
             'overrides --mirror and default HF.',
    )
    parser.add_argument(
        '--mirror', type=str, default='',
        help='Mirror to use (name "hf-mirror" or base URL). Default: official '
             'https://huggingface.co only.',
    )
    parser.add_argument(
        '--connect-timeout', type=int, default=15,
        help='TCP connect timeout seconds (default 15, fail fast).',
    )
    parser.add_argument(
        '--stall-seconds', type=int, default=60,
        help='Abort resume if speed < 1 KiB/s for this many seconds (0=off).',
    )
    parser.add_argument(
        '--timeout-s', type=int, default=30,
        help='Metadata API request timeout seconds (default 30).',
    )
    parser.add_argument(
        '--max-retries', type=int, default=20,
        help='Extra resume retries per file across endpoints (default 20).',
    )
    parser.add_argument(
        '--curl-exe', type=str, default='curl.exe',
        help='Path or name of curl binary (default: curl.exe).',
    )
    parser.add_argument(
        '--preset-qwen35-4b', action='store_true',
        help='Use verified 11-file Qwen3.5-4B list (skips API query).',
    )
    parser.add_argument(
        '--include-gguf', action='store_true',
        help='Also include top-level .gguf files alongside safetensors.',
    )
    parser.add_argument(
        '--gguf-only', action='store_true',
        help='Select only top-level .gguf weights (skip safetensors/configs).',
    )
    parser.add_argument(
        '--pattern', action='append', default=None,
        help='Weight filter: case-insensitive substring or glob (repeatable). '
             'Example: --pattern "*Q4_K_M*.gguf". Configs still included.',
    )
    parser.add_argument(
        '--exclude', action='append', default=None,
        help='Exclude files matching substring or glob (repeatable).',
    )
    parser.add_argument(
        '--no-head-check', action='store_true',
        help='Skip HTTP HEAD size/ETag checks before downloading files.',
    )
    parser.add_argument(
        '--no-proxy', action='store_true',
        help='Force direct download bypassing system proxy.',
    )
    parser.add_argument(
        '--list-only', action='store_true',
        help='Only print planned files and sizes; download nothing.',
    )
    args = parser.parse_args()

    default_dir = Path.cwd() / 'local_models' / args.repo.split('/')[-1]
    out_dir = args.out_dir or default_dir
    try:
        endpoints = _resolve_endpoints(args.endpoint, args.mirror)
    except RuntimeError as exc:
        print(f'Invalid endpoint option: {exc}', flush=True)
        return 1
    source = _endpoint_source(endpoints)
    print(f'Source: {source}; endpoints in order: {endpoints}', flush=True)

    try:
        if args.preset_qwen35_4b:
            if source == 'modelscope':
                raise RuntimeError(
                    '--preset-qwen35-4b is HF-only; omit it for ModelScope.'
                )
            if args.gguf_only or args.include_gguf:
                print('WARNING: preset manifest has no GGUF entries; use '
                      'API tree (omit --preset-qwen35-4b) for GGUF repos.',
                      flush=True)
            selected = _filter_preset(
                _preset_qwen35_4b(), args.pattern, args.exclude
            )
            print('Using preset 11-file manifest (zero API calls).', flush=True)
        else:
            t_s = int(args.timeout_s)
            if source == 'modelscope':
                tree = _fetch_modelscope_tree(args.repo, endpoints, t_s)
            else:
                tree = _fetch_repo_tree(args.repo, endpoints, t_s)
            selected = _select_needed_files(
                tree, include_gguf=args.include_gguf,
                gguf_only=args.gguf_only, patterns=args.pattern,
                excludes=args.exclude,
            )
    except FetchBlockedError as exc:
        print(f'STOPPED by server policy/rate-limit: {exc}', flush=True)
        return 2
    except Exception as exc:
        print(f'Failed to query repository metadata: {exc}', flush=True)
        return 1

    print(f'Selected {len(selected)} files', flush=True)
    for e in selected:
        if e['size'] > 0:
            line = f"  {e['path']:50s} {e['size'] / 1e9:.3f} GB"
        else:
            line = f"  {e['path']}"
        print(line, flush=True)
    if args.list_only:
        print('List-only mode: no files downloaded.', flush=True)
        return 0

    curl_path = shutil.which(args.curl_exe)
    if not curl_path:
        print(f'curl executable not found: {args.curl_exe}', flush=True)
        return 1
    print(f'Using curl: {curl_path} (native progress bar below)', flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    try:
        for idx, entry in enumerate(selected, 1):
            print(f'[{idx}/{len(selected)}] {entry["path"]}', flush=True)
            st = _download_one(
                entry, endpoints, args.repo, out_dir, curl_path,
                int(args.connect_timeout), int(args.stall_seconds),
                int(args.max_retries), not args.no_proxy,
                check_head=(not args.no_head_check
                            and source != 'modelscope'),
                timeout_s=int(args.timeout_s),
                source=source,
            )
            summary.append({'path': entry['path'], 'status': st})
    except FetchBlockedError as exc:
        print(f'STOPPED (auth / rate limit / blocked): {exc}', flush=True)
        return 2
    except Exception as exc:
        print(f'Download stopped with error: {exc}', flush=True)
        return 1

    manifest = out_dir / 'download_manifest.json'
    if not manifest.exists():
        with manifest.open('w', encoding='utf-8') as fh:
            json.dump({'repo': args.repo, 'files': summary}, fh, indent=2)
    print(f'All selected files ready in {out_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
