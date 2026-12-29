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
        self._hf = None

    def _init_hf(self) -> None:
        """Lazily load local HF prompt encoder for route-A features."""
        import torch
        from transformers import AutoModel, AutoTokenizer
        from src.backbones import _find_text_decoder
        ec = self._cfg['extract']
        path = (str(ec.get('hf_model_path') or '')
                or str(self._cfg['model']['model_name_or_path']))
        dev = str(ec.get('hf_device', 'cuda'))
        if dev.startswith('cuda') and not torch.cuda.is_available():
            dev = 'cpu'
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        full = AutoModel.from_pretrained(
            path, local_files_only=True, use_kernels=False)
        body = _find_text_decoder(full)
        del full
        dt = str(ec.get('hf_dtype', 'auto')).lower()
        if dt in ('bfloat16', 'bf16'):
            body = body.to(dtype=torch.bfloat16)
        elif dt in ('float16', 'fp16', 'half'):
            body = body.to(dtype=torch.float16)
        elif dt in ('float32', 'fp32'):
            body = body.to(dtype=torch.float32)
        body.eval()
        for p in body.parameters():
            p.requires_grad_(False)
        body.to(dev)
        self._hf = (tok, body, dev, torch)

    def _hf_batch(self, texts: list[str]) -> np.ndarray:
        if self._hf is None:
            self._init_hf()
        tok, body, dev, torch = self._hf
        mlen = int(self._cfg['prompt']['max_text_tokens'])
        enc = tok(list(texts), padding=True, truncation=True,
                  max_length=mlen, return_tensors='pt')
        ids = enc['input_ids'].to(dev)
        am = enc['attention_mask'].to(dev)
        emb_layer = body.get_input_embeddings()
        emb = emb_layer(ids)
        try:
            out = body(inputs_embeds=emb, attention_mask=am,
                       use_cache=False)
            h = out.last_hidden_state if hasattr(
                out, 'last_hidden_state') else out[0]
        except Exception:
            out = body(input_ids=ids, attention_mask=am, use_cache=False)
            h = out.last_hidden_state if hasattr(
                out, 'last_hidden_state') else out[0]
        w = am.unsqueeze(-1).to(h.dtype)
        pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return pooled.float().cpu().numpy().astype(np.float32)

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
        backend = ('mock' if mock else
                   str(ec.get('backend', 'http')))
        dim = int(ec['mock_dim'])
        if backend == 'hf_local':
            self._init_hf()
            dim = int(self._hf[1].get_input_embeddings().embedding_dim)
        try:
            iterator = progress_iter(list(enumerate(batches)), max(
                    len(batches), 1), 'extract', step_pct=2.0)
            for bi, batch_texts in iterator:
                if backend == 'mock':
                    arr = np.stack([self._mock_vec(
                                t, dim) for t in batch_texts], axis=0)
                elif backend == 'hf_local':
                    arr = self._hf_batch(batch_texts)
                    dim = int(arr.shape[1])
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
        meta = {'mock': bool(mock), 'backend': backend, 'model_name': str(
                ec['model_name'] if backend != 'hf_local' else (
                    ec.get('hf_model_path')
                    or self._cfg['model']['model_name_or_path'])),
                'pooling': str(ec.get('hf_pooling', 'mean')), 'dim': int(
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
    parser.add_argument(
        '--backend', choices=('http', 'hf_local'), default=None,
        help='Override extract.backend (http or hf_local).'
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backend is not None:
        cfg['extract']['backend'] = args.backend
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
