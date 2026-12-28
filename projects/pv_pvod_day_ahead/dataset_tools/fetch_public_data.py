# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-25
# @author yinlb
"""Download selected public renewable datasets into ignored data/ folder.

Only public, open-access, direct HTTP(S) URLs that do not require accounts
or login sessions are listed here. Downloads verify exact byte size and
MD5 checksum where published, report progress every 10%, and never
overwrite an existing file (mismatched existing files raise an error).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE_OUT = ROOT / 'projects/pv_pvod_day_ahead/data/public_datasets'
S3_OEDI = 'https://oedi-data-lake.s3.amazonaws.com'
S3_NS = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}


def _z(rec_id: int, key: str) -> str:
    """Build a Zenodo API file content URL."""
    return f'https://zenodo.org/api/records/{rec_id}/files/{key}/content'


GROUPS = {
    'mipv': {
        'name': 'MIPV-NWP-PINN (Zenodo 19551487, CC BY 4.0)',
        'license': 'CC BY 4.0',
        'out': 'mipv_nwp_pinn',
        'files': [
            {
                'key': 'data.rar',
                'url': _z(19551487, 'data.rar'),
                'size': 7678119,
                'md5': 'fc1512d0c65f4ddbb5373ed90251a477',
            },
            {
                'key': 'readme.pdf',
                'url': _z(19551487, 'readme.pdf'),
                'size': 238217,
                'md5': '237dd04b0830fa9851a34a2c3af9a5f4',
            },
            {
                'key': 'code.rar',
                'url': _z(19551487, 'code.rar'),
                'size': 3927938,
                'md5': 'd0f0b8243ce91f8dfe99751fe5f7d952',
            },
        ],
    },
    'mipv_raw': {
        'name': 'MIPV-NWP-PINN raw WRF/FNL files (Zenodo 19551487)',
        'license': 'CC BY 4.0',
        'out': 'mipv_nwp_pinn',
        'files': [
            {
                'key': 'wrf.rar',
                'url': _z(19551487, 'wrf.rar'),
                'size': 3653231150,
                'md5': '423141223edbc04b20630723fdf001b8',
            },
            {
                'key': 'FNL_data.zip',
                'url': _z(19551487, 'FNL_data.zip'),
                'size': 6247266663,
                'md5': '90bbfb5d8e4194bab4e5e0e18f39e7d6',
            },
        ],
    },
    'pimbn': {
        'name': 'PIMBN tropical PV + Open-Meteo NWP (Zenodo 25391000)',
        'license': 'CC BY 4.0',
        'out': 'pimbn',
        'files': [
            {
                'key': 'PIMBN_PV_Forecast_code_models_results.zip',
                'url': _z(
                    25391000, 'PIMBN_PV_Forecast_code_models_results.zip'
                ),
                'size': 8104826,
                'md5': 'edabfa34501d51f0849e6ba88752a2c0',
            },
        ],
    },
    'dkasc': {
        'name': 'DKASC daily mirror (Zenodo 17179229, CC BY 4.0)',
        'license': 'CC BY 4.0',
        'out': 'dkasc_mirror',
        'files': [
            {
                'key': 'Alice1A.csv',
                'url': _z(17179229, 'Alice1A.csv'),
                'size': 146954,
                'md5': 'c04be92d2e8f5a80b0f04233eaca9ca4',
            },
            {
                'key': 'Alice38.csv',
                'url': _z(17179229, 'Alice38.csv'),
                'size': 145944,
                'md5': '2b8e61ad8aa9e1ff22ab5ddb7df2b034',
            },
            {
                'key': 'Yulara1.csv',
                'url': _z(17179229, 'Yulara1.csv'),
                'size': 183940,
                'md5': 'be1588908ba078fc764fe2a4c808965d',
            },
            {
                'key': 'Yulara5.csv',
                'url': _z(17179229, 'Yulara5.csv'),
                'size': 186233,
                'md5': 'f2560ab3007ccd5b2fb3df6fdc8cafd8',
            },
        ],
    },
    'pvdaq': {
        'name': 'PVDAQ public data lake (OEDI S3, CC BY 4.0)',
        'license': 'CC BY 4.0',
        'out': 'pvdaq',
        'files': [],
    },
    'pvdaq_sysmeta': {
        'name': 'PVDAQ all per-system metadata JSONs (OEDI S3)',
        'license': 'CC BY 4.0',
        'out': 'pvdaq_system_metadata',
        'files': [],
    },
    'pvdaq_mw': {
        'name': 'PVDAQ full CSV histories for conventional MW systems',
        'license': 'CC BY 4.0',
        'out': 'pvdaq_mw',
        'files': [],
    },
    'solete_samples': {
        'name': 'SOLETE official GitHub samples and v4 checksums',
        'license': 'See SOLETE repository and Data in Brief citation',
        'out': 'solete_official_samples',
        'files': [
            {
                'key': 'SOLETE_sample.h5',
                'url': (
                    'https://raw.githubusercontent.com/DVPombo/SOLETE'
                    '/main/examples/SOLETE_sample.h5'
                ),
                'size': None, 'md5': None,
            },
            {
                'key': 'SOLETE_sample_wind.h5',
                'url': (
                    'https://raw.githubusercontent.com/DVPombo/SOLETE'
                    '/main/examples/SOLETE_sample_wind.h5'
                ),
                'size': None, 'md5': None,
            },
            {
                'key': 'SOLETE_short.h5',
                'url': (
                    'https://raw.githubusercontent.com/DVPombo/SOLETE'
                    '/main/examples/SOLETE_short.h5'
                ),
                'size': None, 'md5': None,
            },
            {
                'key': 'manifest_v4.json',
                'url': (
                    'https://raw.githubusercontent.com/DVPombo/SOLETE'
                    '/main/data/manifest.json'
                ),
                'size': None, 'md5': None,
            },
            {
                'key': 'figshare_README.txt',
                'url': (
                    'https://raw.githubusercontent.com/DVPombo/SOLETE'
                    '/main/data/figshare_README.txt'
                ),
                'size': None, 'md5': None,
            },
        ],
    },
    'energyts': {
        'name': 'EnergyTS TimeSeries Dataset (Zenodo 17099628, CC BY 4.0)',
        'license': 'CC BY 4.0',
        'out': 'energyts',
        'files': [
            {
                'key': 'EnergyEVA_Timeseries_Dataset.zip',
                'url': _z(17099628, 'EnergyEVA_Timeseries_Dataset.zip'),
                'size': 227021996,
                'md5': '662cbf850ecd592d6ff534471460f3f1',
            },
        ],
    },
    'gefcom': {
        'name': 'GEFCom2014 official competition pack (Elsevier mmc1)',
        'license': 'Public academic benchmark; cite Hong et al. (2016)',
        'out': 'gefcom2014',
        'files': [
            {
                'key': 'gefcom2014_mmc1.zip',
                'url': (
                    'https://ars.els-cdn.com/content/image/'
                    '1-s2.0-S0169207016000133-mmc1.zip'
                ),
                'size': 126360077,
                'md5': None,
            },
        ],
    },
    'fets': {
        'name': 'FETS Dataset with NWP runs + ERA5 (Zenodo 21295408)',
        'license': 'CC BY 4.0',
        'out': 'fets',
        'files': [
            {
                'key': 'FETS_Dataset.zip',
                'url': _z(21295408, 'FETS_Dataset.zip'),
                'size': 506197541,
                'md5': '6ebdad71d74a38c0d4db3dd3bcd73a43',
            },
        ],
    },
}


def _s3_list(prefix: str, max_pages: int = 20) -> list[dict]:
    """List S3 objects under prefix via anonymous public XML API."""
    items, token = [], None
    for _ in range(max_pages):
        query = {'list-type': '2', 'prefix': prefix, 'max-keys': '1000'}
        if token:
            query['continuation-token'] = token
        url = f'{S3_OEDI}/?{urllib.parse.urlencode(query)}'
        req = urllib.request.Request(
            url, headers={'User-Agent': 'data-sync/1.0'}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            root = ET.fromstring(r.read().decode('utf-8'))
        for c in root.findall('s3:Contents', S3_NS):
            key = c.find('s3:Key', S3_NS).text
            size = int(c.find('s3:Size', S3_NS).text)
            items.append({'key': key, 'size': size})
        trunc = root.find('s3:IsTruncated', S3_NS).text == 'true'
        if not trunc:
            break
        token = root.find('s3:NextContinuationToken', S3_NS).text
        time.sleep(0.05)
    return items


def _pvdaq_files(cap_mb: float) -> list[dict]:
    """Select PVDAQ metadata, site table and capped modern daily slices."""
    chosen = [
        {
            'key': 'systems_20250729.csv',
            'url': f'{S3_OEDI}/pvdaq/csv/systems_20250729.csv',
            'size': None,
            'md5': None,
        },
        {
            'key': 'site_sample.parquet',
            'url': (
                f'{S3_OEDI}/pvdaq/parquet/site/'
                'part-00000-a1617b0d-de41-4ca8-8586-51326d82d03f'
                '-c000.snappy.parquet'
            ),
            'size': None,
            'md5': None,
        },
    ]
    # Pull one month of daily parquet files for a few early system IDs
    # (partitioned layout: pvdaq/parquet/pvdata/system_id=.../year=.../...)
    budget = float(cap_mb) * 1e6
    for sid in [10, 32, 100, 200]:
        prefix = f'pvdaq/parquet/pvdata/system_id={sid}/year=2018/month=6/'
        objs = [o for o in _s3_list(prefix, max_pages=2)
                if o['key'].endswith('.parquet')]
        for o in objs:
            if budget - o['size'] < 0:
                break
            budget -= o['size']
            local_name = (
                f'system_{sid}__{o["key"].split("/")[-1]}'
            )
            chosen.append({
                'key': local_name,
                'url': f'{S3_OEDI}/{urllib.parse.quote(o["key"])}',
                'size': o['size'],
                'md5': None,
            })
        time.sleep(0.05)
    return chosen


def _s3_list_all(prefix: str) -> list[dict]:
    """List every object under prefix until IsTruncated is false."""
    items, token, pages = [], None, 0
    while True:
        query = {'list-type': '2', 'prefix': prefix, 'max-keys': '1000'}
        if token:
            query['continuation-token'] = token
        url = f'{S3_OEDI}/?{urllib.parse.urlencode(query)}'
        req = urllib.request.Request(
            url, headers={'User-Agent': 'data-sync/1.0'}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            root = ET.fromstring(r.read().decode('utf-8'))
        pages += 1
        for c in root.findall('s3:Contents', S3_NS):
            key = c.find('s3:Key', S3_NS).text
            size = int(c.find('s3:Size', S3_NS).text)
            items.append({'key': key, 'size': size})
        if root.find('s3:IsTruncated', S3_NS).text != 'true':
            return items
        if pages >= 100:
            raise RuntimeError(f'S3 listing exceeded 100 pages: {prefix}')
        token = root.find('s3:NextContinuationToken', S3_NS).text
        time.sleep(0.05)


def _pvdaq_sysmeta_files() -> list[dict]:
    """Build URL list for every unique system_id in systems CSV."""
    src = BASE_OUT / 'pvdaq' / 'systems_20250729.csv'
    with src.open(encoding='utf-8-sig', newline='') as f:
        sids = sorted({row['system_id'] for row in csv.DictReader(f)
                       if row.get('system_id')})
    return [
        {
            'key': f'{sid}_system_metadata.json',
            'url': (
                f'{S3_OEDI}/pvdaq/csv/system_metadata/'
                f'{sid}_system_metadata.json'
            ),
            'size': None, 'md5': None, 'quiet_skip': True,
        }
        for sid in sids
    ]


def _pvdaq_mw_files() -> list[dict]:
    """Full CSV histories + metadata for 5 conventional MW systems."""
    out = []
    for sid in (1332, 1431, 14200, 14201, 14698):
        base_s3 = f'pvdaq/csv/pvdata/system_id={sid}/'
        objs = _s3_list_all(base_s3)
        for o in objs:
            rel = o['key'].split(f'system_id={sid}/', 1)[1]
            if not rel or rel.endswith('/'):
                continue
            out.append({
                'key': f'{sid}/{rel}',
                'url': f'{S3_OEDI}/{urllib.parse.quote(o["key"])}',
                'size': o['size'], 'md5': None, 'quiet_skip': True,
            })
        for m in _s3_list_all(
            f'pvdaq/parquet/metrics/metrics__system_{sid}'
        ):
            if m['key'].endswith('.parquet'):
                out.append({
                    'key': f'metrics/{Path(m["key"]).name}',
                    'url': f'{S3_OEDI}/{urllib.parse.quote(m["key"])}',
                    'size': m['size'], 'md5': None, 'quiet_skip': True,
                })
        out.append({
            'key': f'metadata/{sid}_system_metadata.json',
            'url': f'{S3_OEDI}/pvdaq/csv/system_metadata/'
                   f'{sid}_system_metadata.json',
            'size': None, 'md5': None, 'quiet_skip': True,
        })
        print(f'PVDAQ system {sid}: listed {len(objs)} S3 objects',
              flush=True)
    return out


def _fetch_range(url: str, start: int, end: int) -> bytes:
    """Fetch a single inclusive byte range and verify exact length."""
    req = urllib.request.Request(
        url,
        headers={
            'User-Agent': 'python-urllib/3.13',
            'Range': f'bytes={start}-{end}',
        },
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        if r.status != 206:
            raise ValueError(f'Expected HTTP 206 for range, got {r.status}')
        data = r.read()
    expected = end - start + 1
    if len(data) != expected:
        raise ValueError(f'Range length mismatch: {len(data)} vs {expected}')
    return data


def _download_parallel(item: dict, target: Path, tmp: Path,
                       workers: int = 8) -> tuple[int, str]:
    """Download fixed-size file with parallel ranges into disk offsets."""
    total = int(item['size'])
    n_chunks = max(workers, min(32, total // (8 * 1024 * 1024)))
    bounds = []
    step = total // n_chunks
    for i in range(n_chunks):
        s = i * step
        e = (total - 1) if i == n_chunks - 1 else (s + step - 1)
        bounds.append((s, e))
    t0 = time.time()
    bytes_done = 0
    last_report = 0
    print(f'  {item["key"]}: parallel ranges workers={workers} '
          f'chunks={n_chunks} total={total/1e6:.1f}MB', flush=True)
    with tmp.open('w+b') as f, ThreadPoolExecutor(max_workers=workers) as pool:
        f.truncate(total)
        futs = {
            pool.submit(_fetch_range, item['url'], s, e): i
            for i, (s, e) in enumerate(bounds)
        }
        for fut in as_completed(futs):
            idx = futs[fut]
            part = fut.result()
            bytes_done += len(part)
            s = bounds[idx][0]
            f.seek(s)
            f.write(part)
            pct = int(bytes_done * 100 / total)
            if pct >= last_report + 5 or bytes_done == total:
                sec = time.time() - t0
                print(f'  {item["key"]}: {pct}% '
                      f'({bytes_done/1e6/max(sec,1e-6):.2f} MB/s)', flush=True)
                last_report = (pct // 5) * 5
    digest = _hash_file(tmp)
    if item['md5'] and digest != item['md5']:
        raise ValueError(f'MD5 mismatch for {item["key"]}: {digest}')
    return total, digest


def _download_one(item: dict, out_dir: Path) -> dict:
    """Stream one file with checksum verification and 10% progress."""
    key = item['key']
    target = out_dir / key
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_size = item['size']
    expected_md5 = item['md5']

    if target.exists():
        got_size = target.stat().st_size
        if expected_size is not None and got_size != expected_size:
            raise FileExistsError(
                f'Existing file size differs, not overwritten: {target} '
                f'({got_size} vs {expected_size})'
            )
        if expected_md5:
            md5_now = _hash_file(target)
            if md5_now != expected_md5:
                raise FileExistsError(
                    f'Existing file MD5 differs, not overwritten: {target}'
                )
        if not item.get('quiet_skip', False):
            print(f'SKIP existing verified: {target} bytes={got_size}',
                  flush=True)
        return {
            'file': key, 'bytes': got_size,
            'md5': _hash_file(target) if expected_md5 else None,
            'url': item['url'], 'status': 'skipped_existing',
        }

    t0 = time.time()
    tmp = target.with_name(target.name + '.part')
    if tmp.exists():
        if expected_size is None or tmp.stat().st_size != expected_size:
            tmp = target.with_name(f'{target.name}.part{int(t0)}')
        else:
            md5_tmp = _hash_file(tmp)
            if expected_md5 and md5_tmp != expected_md5:
                tmp = target.with_name(f'{target.name}.part{int(t0)}')
            else:
                os.rename(tmp, target)
                print(
                    f'OK completed .part renamed: {target} '
                    f'({expected_size})',
                    flush=True,
                )
                return {
                    'file': key, 'bytes': expected_size, 'md5': md5_tmp,
                    'url': item['url'], 'status': 'renamed_complete_part',
                }

    if expected_size and expected_size >= 16 * 1024 * 1024:
        written, md5_hex = _download_parallel(item, target, tmp)
        os.rename(tmp, target)
        sec = time.time() - t0
        print(
            f'OK {key}: {written} bytes in {sec:.1f}s '
            f'({written/1e6/max(sec,1e-6):.2f} MB/s)',
            flush=True,
        )
        return {
            'file': key, 'bytes': written, 'md5': md5_hex,
            'url': item['url'], 'status': 'downloaded_parallel',
        }

    req = urllib.request.Request(
        item['url'], headers={'User-Agent': 'python-urllib/3.13'}
    )
    t0 = time.time()
    digest = hashlib.md5()
    written = 0
    last_pct = -10
    with urllib.request.urlopen(req, timeout=120) as r:
        header_len = r.headers.get('Content-Length')
        total = int(header_len) if header_len else expected_size
        with tmp.open('wb') as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if total and written % (1024 * 1024) == 0:
                    pct = int(written * 100 / total)
                    step = (pct // 10) * 10
                    if step >= last_pct + 10 and step < 100:
                        mb_s = written / 1e6 / max(time.time() - t0, 1e-6)
                        print(f'  {key}: {step}% ({mb_s:.1f} MB/s)',
                              flush=True)
                        last_pct = step
    if expected_size is not None and written != expected_size:
        raise ValueError(
            f'Size mismatch for {key}: got {written}, expected {expected_size}'
        )
    md5_hex = digest.hexdigest()
    if expected_md5 and md5_hex != expected_md5:
        raise ValueError(f'MD5 mismatch for {key}: {md5_hex}')
    os.rename(tmp, target)  # atomic; fails on Windows if target exists
    sec = time.time() - t0
    print(
        f'OK {key}: {written} bytes in {sec:.1f}s '
        f'({written/1e6/max(sec,1e-6):.1f} MB/s)',
        flush=True,
    )
    return {
        'file': key, 'bytes': written, 'md5': md5_hex,
        'url': item['url'], 'status': 'downloaded',
    }


def _hash_file(path: Path) -> str:
    """Compute MD5 of a local file in 1 MiB chunks."""
    h = hashlib.md5()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _run_items(files: list[dict], out_dir: Path, workers: int) -> list[dict]:
    """Download items sequentially or in parallel with 404 logging."""
    def _one(idx: int, it: dict) -> tuple[int, dict]:
        try:
            return idx, _download_one(it, out_dir)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return idx, {
                    'file': it['key'], 'bytes': 0, 'md5': None,
                    'url': it['url'], 'status': 'missing_404',
                }
            raise

    if workers <= 1:
        return [_one(i, it)[1] for i, it in enumerate(files)]
    results = [None] * len(files)
    done, bytes_done, last_pct = 0, 0, -5
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, i, it) for i, it in enumerate(files)]
        for fut in as_completed(futs):
            idx, rec = fut.result()
            results[idx] = rec
            done += 1
            bytes_done += int(rec['bytes'])
            pct = int(done * 100 / max(len(files), 1))
            if pct >= last_pct + 5 or done == len(files):
                sec = max(time.time() - t0, 1e-6)
                print(f'  progress: {done}/{len(files)} ({pct}%) '
                      f'{bytes_done/1e6:.1f} MB in {sec:.0f}s '
                      f'({bytes_done/1e6/sec:.2f} MB/s)', flush=True)
                last_pct = (pct // 5) * 5
    return results


def main() -> int:
    """Download requested groups sequentially and write per-group manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', default='mipv,pimbn,dkasc,pvdaq')
    parser.add_argument('--pvdaq-cap-mb', type=float, default=80.0)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    for g in [x.strip() for x in args.groups.split(',') if x.strip()]:
        spec = GROUPS[g]
        out_dir = BASE_OUT / spec['out']
        out_dir.mkdir(parents=True, exist_ok=True)
        files = list(spec['files'])
        if g == 'pvdaq':
            files = _pvdaq_files(args.pvdaq_cap_mb)
        elif g == 'pvdaq_sysmeta':
            files = _pvdaq_sysmeta_files()
        elif g == 'pvdaq_mw':
            files = _pvdaq_mw_files()
        print(f'=== Group {g}: {spec["name"]} files={len(files)} ===',
              flush=True)
        results = _run_items(files, out_dir, args.workers)
        manifest = {
            'group': g, 'name': spec['name'], 'license': spec['license'],
            'total_files': len(results),
            'n_missing_404': sum(
                1 for r in results if r['status'] == 'missing_404'
            ),
            'total_bytes': sum(r['bytes'] for r in results),
            'files': results,
        }
        mpath = out_dir / 'manifest.json'
        # Refuse to overwrite a differing manifest unless identical
        payload = json.dumps(manifest, indent=2, ensure_ascii=False) + '\n'
        if mpath.exists():
            prev = json.loads(mpath.read_text(encoding='utf-8'))
            if prev.get('files') != manifest['files']:
                mpath = out_dir / f'manifest_{int(time.time())}.json'
        mpath.write_text(payload, encoding='utf-8')
        print(f'Group {g} done: {manifest["total_bytes"]/1e6:.2f} MB, '
              f'manifest={mpath}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
