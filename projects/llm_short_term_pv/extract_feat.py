# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Offline LLM prompt embedding extractor (Route A precomputation).

Pure standard library HTTP to a local OpenAI-compatible /v1/embeddings endpoint
(e.g. llama.cpp server with --embeddings and small -c context). Never overwrites
output files; supports resumable merging into a new output file and offline
--mock mode for local pipeline verification.

Examples:
  python extract_feat.py --from-pvod --out D:/cache/qwen35_prompts.npz
  python extract_feat.py --from-pvod --mock --out temp/mock_prompts.npz
  python extract_feat.py --from-pvod --limit 5 --out D:/cache/smoke5.npz
"""

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from src.config import load_config
from src.utils import progress_iter


class ExtractBlockedError(RuntimeError):
    """Raised on auth, missing model or rate-limit errors (no retry)."""


class FeatureExtractor:
    """Extract, verify and write prompt embedding caches without overwrites."""

    def __init__(self, cfg: dict) -> None:
        self._cfg = copy.deepcopy(cfg)

    @staticmethod
    def _mock_vec(text: str, dim: int) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode('utf-8')).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(int(dim)).astype(np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-12)

    def _http_batch(self, texts: list[str]) -> np.ndarray:
        ec = self._cfg['extract']
        url = str(ec['embeddings_url'])
        payload = json.dumps({'model': ec['model_name'
                ], 'input': list(texts)}).encode('utf-8')
        req = Request(url, data=payload, headers={
                'Content-Type': 'application/json'}, method='POST')
        try:
            with urlopen(req, timeout=int(ec['request_timeout_s'])) as resp:
                raw = json.loads(resp.read().decode('utf-8'))
        except HTTPError as e:
            if e.code in (401, 403, 404, 429):
                raise ExtractBlockedError(
                    f'HTTP {
                        e.code
                    } from embeddings endpoint (stopped, no retry).') from e
            raise RuntimeError(f'HTTP {
                    e.code} from embeddings endpoint (stopped).') from e
        except (URLError, TimeoutError, OSError) as e:
            raise RuntimeError(f'Embeddings connection failed: {e}') from e
        data = raw.get('data')
        if not isinstance(data, list) or not data:
            raise RuntimeError(f'Unexpected embeddings response keys: {list(
                        raw.keys())}')
        ordered = sorted(data, key=lambda d: int(d.get('index', 0)))
        vecs = np.asarray([d['embedding'] for d in ordered], dtype=np.float32)
        if vecs.shape[0] != len(texts):
            raise RuntimeError(f'Batch size mismatch: got {vecs.shape[0
                    ]} expected {len(texts)}')
        return vecs

    def run(self, texts: list[str], out_path: Path, limit: int = 0,
            resume_from: Path | None = None, mock: bool = False) -> Path:
        """Extract embeddings and write a new .npz file atomically checked."""
        out = Path(out_path).resolve()
        if out.exists():
            raise FileExistsError(f'Refusing to overwrite existing cache: {
                    out}')
        out.parent.mkdir(parents=True, exist_ok=True)
        uniq = list(dict.fromkeys(texts))
        if int(limit) > 0:
            uniq = uniq[:int(limit)]
        if not uniq:
            raise ValueError('No input prompt texts to extract.')

        done_h, done_v = [], []
        if resume_from is not None:
            rp = Path(resume_from).resolve()
            if not rp.is_file():
                raise FileNotFoundError(f'resume_from cache missing: {rp}')
            z = np.load(rp, allow_pickle=False)
            old_h = [str(h) for h in z['hashes'].tolist()]
            old_v = np.asarray(z['vectors'], dtype=np.float32)
            old_map = {h: old_v[i] for i, h in enumerate(old_h)}
            for t in uniq:
                h = FeatureExtractor._hash(t)
                if h in old_map:
                    done_h.append(h)
                    done_v.append(old_map[h])
        remaining = [t for t in uniq if FeatureExtractor._hash(
                t) not in set(done_h)]
        ec = self._cfg['extract']
        bs = max(1, int(ec['http_batch_size']))
        batches = [remaining[i:i + bs] for i in range(0, len(remaining), bs)]
        total_items = len(uniq)
        new_rows = {}
        dim = int(ec['mock_dim'])
        try:
            iterator = progress_iter(list(enumerate(batches)), max(
                    len(batches), 1), 'extract', step_pct=2.0)
            for bi, batch_texts in iterator:
                if mock:
                    arr = np.stack([self._mock_vec(
                                t, dim) for t in batch_texts], axis=0)
                else:
                    arr = self._http_batch(batch_texts)
                    dim = int(arr.shape[1])
                for t, v in zip(batch_texts, arr):
                    new_rows[FeatureExtractor._hash(t)] = np.asarray(
                        v, dtype=np.float32)
                time.sleep(float(ec['request_sleep_s']))
        except Exception:
            part = out.with_name(out.name + f'.partial{int(time.time())}.npz')
            if not part.exists() and (done_h or new_rows):
                ph = list(done_h) + list(new_rows.keys())
                pv = list(done_v) + [new_rows[h] for h in new_rows]
                np.savez(part, hashes=np.asarray(ph
                    ), vectors=np.stack(pv).astype(
                        np.float32), meta=np.array(json.dumps(
                            {'mock': mock, 'partial': True})))
            print(f'STOPPED extraction; partial results saved to: {
                    part if (done_h or new_rows
                    ) else "none"}', flush=True)
            raise

        final_hashes = [FeatureExtractor._hash(t) for t in uniq]
        done_map = dict(zip(done_h, done_v))
        final_vecs = np.stack([
            done_map[h] if h in done_map else new_rows[h]
            for h in final_hashes
        ]).astype(np.float32)
        meta = {'mock': bool(mock), 'model_name': str(
                ec['model_name']), 'dim': int(
                dim), 'count': int(len(uniq)), 'limit': int(limit)}
        with out.open('xb') as fh:
            np.savez(fh, hashes=np.asarray(
                    final_hashes), vectors=final_vecs.astype(
                    np.float32), meta=np.array(json.dumps(meta)))
        print(f'Wrote {len(final_hashes)} prompt vectors (dim={
                dim}) to {out}', flush=True)
        return out

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def copy(self) -> 'FeatureExtractor':
        return copy.deepcopy(self)


def _collect_pvod_texts(cfg: dict) -> list[str]:
    from src.bundle import build_data_bundle
    b = build_data_bundle(cfg)
    texts = []
    for ds in b.datasets().values():
        texts.extend(ds.prompt_texts)
    return list(dict.fromkeys(texts))


def _collect_texts_file(path: Path) -> list[str]:
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def main() -> int:
    """CLI entry for offline prompt feature extraction."""
    pdir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description='Offline LLM prompt embedding extractor (stdlib HTTP).')
    parser.add_argument('--config', type=Path, default=pdir / 'config.yaml')
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        '--from-pvod', action='store_true',
        help='Build prompts from configured PVOD bundle.'
    )
    src.add_argument(
        '--texts-file', type=Path,
        default=None, help='UTF-8 text file with one prompt per line.'
    )
    parser.add_argument(
        '--out', type=Path,
        required=True, help='New output .npz path (never overwritten).'
    )
    parser.add_argument(
        '--limit', type=int,
        default=0, help='Extract at most N unique prompts for smoke (0 = all).'
    )
    parser.add_argument(
        '--resume-from', type=Path,
        default=None,
        help='Existing .npz to reuse (read-only, merged to new --out).'
    )
    parser.add_argument(
        '--mock', action='store_true',
        help='Offline deterministic mock vectors for pipeline tests.'
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        texts = _collect_pvod_texts(cfg
        ) if args.from_pvod else _collect_texts_file(args.texts_file)
        extractor = FeatureExtractor(cfg)
        extractor.run(texts, args.out, int(args.limit
            ), args.resume_from, bool(args.mock))
    except ExtractBlockedError as e:
        print(f'BLOCKED STOP: {e}', flush=True)
        return 2
    except Exception as e:
        print(f'Extraction stopped with error: {e}', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
