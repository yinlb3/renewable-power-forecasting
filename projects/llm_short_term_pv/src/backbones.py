# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Text encoders for route A (cache), B (frozen HF), C (LoRA)."""

import copy
import inspect

import numpy as np
import torch
import torch.nn as nn

from .lora import LoRALinear, inject_lora


def load_cache_meta_vectors(cache_npz_path: str, allow_mock: bool):
    """Load cache vectors and hash list from npz, enforcing mock policy."""
    if not cache_npz_path:
        raise ValueError('model.cache_npz_path is empty for llm_mode=cache.')
    data = np.load(cache_npz_path, allow_pickle=False)
    if 'hashes' not in data or 'vectors' not in data:
        raise ValueError(f'Cache file missing hashes/vectors: {cache_npz_path}')
    hashes = [str(h) for h in data['hashes'].tolist()]
    vecs = np.asarray(data['vectors'], dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[0] != len(hashes):
        raise ValueError('Cache vectors shape inconsistent with hashes.')
    is_mock = False
    if 'meta' in data:
        import json
        meta = json.loads(str(data['meta'].item()))
        is_mock = bool(meta.get('mock', False))
    if is_mock and not allow_mock:
        raise ValueError('Refusing mock LLM cache in non-demo mode.')
    return hashes, vecs, is_mock


def cache_vector_dim(cache_npz_path: str) -> int:
    """Read embedding dimension from a feature cache without loading it."""
    if not cache_npz_path:
        raise ValueError('cache path is empty for cache_vector_dim.')
    with np.load(cache_npz_path, allow_pickle=False) as data:
        if 'meta' in data:
            import json
            try:
                meta = json.loads(str(data['meta'].item()))
                if 'dim' in meta:
                    return int(meta['dim'])
            except (ValueError, TypeError):
                pass
        if 'vectors' not in data:
            raise ValueError(f'Cache file missing vectors: {cache_npz_path}')
        return int(data['vectors'].shape[1])


def build_lookup_indices(cache_hashes: list[str], sample_hashes: list[
        str]) -> np.ndarray:
    """Map each sample prompt hash to its global row index in cache vectors."""
    lookup = {h: i for i, h in enumerate(cache_hashes)}
    out = []
    missing = 0
    for h in sample_hashes:
        if h not in lookup:
            missing += 1
            out.append(0)
        else:
            out.append(lookup[h])
    if missing > 0:
        raise KeyError(
            f'{missing}/{
                len(sample_hashes)} sample prompts missing from LLM cache. '
            'Run extract_feat.py --from-pvod for a complete cache first.'
        )
    return np.asarray(out, dtype=np.int64)


def _make_random_bank(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Deterministic unit-norm random feature bank of shape (N, D)."""
    rng = np.random.default_rng(int(seed) + 20011)
    arr = rng.standard_normal((int(shape[0]), int(shape[1])))
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-12)
    return arr.astype(np.float32)


def _normalize_bank(vecs: np.ndarray, mode: str,
                    ref: np.ndarray | None = None) -> np.ndarray:
    """Apply optional geometry correction to a prompt embedding bank.

    ``ref`` is an optional 1D boolean mask selecting the rows used to
    estimate the centering mean (e.g. train-split prompts only). When None
    the whole bank mean is used (legacy behavior).
    """
    v = np.asarray(vecs, dtype=np.float64)
    m = str(mode).lower()
    if m in ('none', ''):
        return v.astype(np.float32)
    if ref is None:
        mu = v.mean(axis=0, keepdims=True)
    else:
        mu = v[np.asarray(ref, dtype=bool)].mean(axis=0, keepdims=True)
    c = v - mu
    if m == 'center':
        return c.astype(np.float32)
    if m == 'l2':
        out = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return out.astype(np.float32)
    if m == 'center_l2':
        out = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
        return out.astype(np.float32)
    if m == 'whiten':
        cov = (c.T @ c) / max(c.shape[0] - 1, 1)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 0.0)
        eps = max(evals.mean() * 1e-6, 1e-12)
        w = (c @ evecs) / np.sqrt(evals + eps)
        return w.astype(np.float32)
    raise ValueError(f'Unknown cache_norm mode: {mode}')


class CachedTextBackbone(nn.Module):
    """Route A: project precomputed prompt embeddings from npz cache."""

    def __init__(self, prompt_hashes: list[str], cache_npz_path: str,
                 out_dim: int, allow_mock: bool,
                 random_features: bool = False,
                 seed: int = 0, norm: str = 'none',
                 fit_hashes: list[str] | None = None) -> None:
        super().__init__()
        self._fixed = False
        self._out_dim = int(out_dim)
        self._random_features = bool(random_features)
        self._norm = str(norm)
        if not cache_npz_path:
            raise ValueError(
                'model.cache_npz_path is empty for llm_mode=cache.')
        hashes, vecs, _ = load_cache_meta_vectors(cache_npz_path, allow_mock)
        if self._random_features:
            vecs = _make_random_bank(vecs.shape, seed)
        else:
            ref = None
            if fit_hashes:
                pos = {h: i for i, h in enumerate(hashes)}
                sel = [pos[h] for h in dict.fromkeys(fit_hashes)
                       if h in pos]
                if sel:
                    ref = np.zeros(len(hashes), dtype=bool)
                    ref[sel] = True
            vecs = _normalize_bank(vecs, self._norm, ref)
        self.register_buffer('_bank', torch.from_numpy(vecs.copy()))
        self._proj = nn.Linear(int(vecs.shape[1]), self._out_dim)

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def fixed_device(self) -> bool:
        return self._fixed

    def forward(self, batch: dict) -> torch.Tensor:
        idx = batch['prompt_lookup'].long()
        return self._proj(self._bank[idx])

    def copy(self):
        return copy.deepcopy(self)


class ToyTextBackbone(nn.Module):
    """Pure PyTorch stand-in text encoder for synthetic demos/tests only."""

    def __init__(self, cfg_model: dict, freeze_base: bool, use_lora: bool
    ) -> None:
        super().__init__()
        self._fixed = False
        self._out_dim = int(cfg_model['d_model'])
        d = int(cfg_model['toy_hidden_dim'])
        vocab = int(cfg_model['toy_vocab_size'])
        self._emb = nn.Embedding(vocab, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=2, dim_feedforward=2 * d, batch_first=True,
            dropout=0.0,
        )
        self._body = nn.TransformerEncoder(
            layer, num_layers=int(cfg_model['toy_layers']),
            enable_nested_tensor=False)
        self._sp_n = int(cfg_model['soft_prompt_tokens'])
        self._soft_param = (
            nn.Parameter(torch.randn(1, self._sp_n, d) * 0.02)
            if self._sp_n > 0 else None
        )
        self._proj = nn.Linear(d, self._out_dim)
        if freeze_base:
            for p in self._emb.parameters():
                p.requires_grad_(False)
            for p in self._body.parameters():
                p.requires_grad_(False)
        if use_lora:
            self._injected = inject_lora(
                self._body, ['linear1', 'linear2', 'out_proj'],
                int(cfg_model['lora_rank']), float(cfg_model['lora_alpha']),
            )

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def fixed_device(self) -> bool:
        return self._fixed

    def forward(self, batch: dict) -> torch.Tensor:
        ids = batch['prompt_ids'].long()
        mask = batch['prompt_mask'].float()
        tok = self._emb(ids)
        if self._soft_param is not None:
            sp = self._soft_param.expand(ids.shape[0], -1, -1)
            tok = torch.cat([sp, tok], dim=1)
            ones = torch.ones(ids.shape[0], sp.shape[1], device=ids.device)
            mask = torch.cat([ones, mask], dim=1)
        pad_mask = mask < 0.5
        h = self._body(tok, src_key_padding_mask=pad_mask)
        w = mask.unsqueeze(-1)
        pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return self._proj(pooled)

    def copy(self):
        return copy.deepcopy(self)


def _find_text_decoder(model: nn.Module) -> nn.Module:
    """Find deepest text decoder with inputs_embeds and layers."""
    candidates = []
    for name, mod in model.named_modules():
        fwd = getattr(mod, 'forward', None)
        if fwd is None or not hasattr(mod, 'layers'):
            continue
        try:
            params = inspect.signature(fwd).parameters
        except (TypeError, ValueError):
            continue
        if 'inputs_embeds' not in params:
            continue
        pv = params.get('pixel_values')
        if pv is not None and pv.default is inspect.Parameter.empty:
            continue
        candidates.append((len(name), name, mod))
    if not candidates:
        raise RuntimeError(
            'Could not locate pure text decoder submodule in HF model.')
    candidates.sort(key=lambda t: t[0])
    return candidates[-1][2]


class HFTextBackbone(nn.Module):
    """Frozen Hugging Face text model with soft prompts and optional LoRA.

    Imports transformers lazily; never downloads weights when local path given.
    """

    def __init__(self, cfg: dict, use_lora: bool) -> None:
        super().__init__()
        m = cfg['model']
        from transformers import AutoModel, BitsAndBytesConfig

        path = str(m['model_name_or_path'])
        qbits = int(m['quant_bits'])
        kw = {'local_files_only': True, 'use_kernels': False}
        device_str = str(cfg['training']['device'])
        self._fixed = False
        rand_init = bool(m.get('random_init_backbone', False))
        if qbits in (8, 4) and not rand_init:
            bnb_cfg = BitsAndBytesConfig(
                load_in_8bit=(qbits == 8),
                load_in_4bit=(qbits == 4),
            )
            kw['quantization_config'] = bnb_cfg
            kw['device_map'] = {'': device_str}
            self._fixed = True
        if rand_init:
            from transformers import AutoConfig
            arch_cfg = AutoConfig.from_pretrained(
                path, local_files_only=True)
            full = AutoModel.from_config(arch_cfg)
            full = full.to(dtype=torch.bfloat16)
        else:
            full = AutoModel.from_pretrained(path, **kw)
        body = _find_text_decoder(full)
        del full
        self._body = body
        self._out_dim = int(m['d_model'])
        for p in self._body.parameters():
            p.requires_grad_(False)
        self._body.eval()
        if bool(m['gradient_checkpointing']) and hasattr(
            self._body, 'gradient_checkpointing_enable'):
            self._body.gradient_checkpointing_enable()
        d_emb = int(self._body.get_input_embeddings().embedding_dim)
        self._sp_n = int(m['soft_prompt_tokens'])
        if self._sp_n > 0:
            self._soft_param = nn.Parameter(torch.randn(
                    1, self._sp_n, d_emb) * 0.01)
        else:
            self._soft_param = None
        if use_lora:
            inject_lora(
                self._body, list(m['lora_target_substrings']),
                int(m['lora_rank']), float(m['lora_alpha']),
                float(m['lora_dropout']),
            )
        self._proj = nn.Linear(d_emb, self._out_dim)
        self._align_dtype()

    def _align_dtype(self) -> None:
        """Cast trainable wrapper modules to the body's parameter dtype."""
        try:
            dtype = next(self._body.parameters()).dtype
        except StopIteration:
            return
        self._proj.to(dtype=dtype)
        if self._soft_param is not None:
            self._soft_param.data = self._soft_param.data.to(dtype=dtype)
        for name, mod in self._body.named_modules():
            if isinstance(mod, LoRALinear):
                mod._a.to(dtype=dtype)
                mod._b.to(dtype=dtype)

    def to_train_device(self, device) -> 'HFTextBackbone':
        """Move wrapper modules (and unquantized body) to target device."""
        if not self._fixed:
            return self.to(device)
        dev = torch.device(device)
        self._proj.to(dev)
        if self._soft_param is not None:
            self._soft_param.data = self._soft_param.data.to(dev)
        for _, mod in self._body.named_modules():
            if isinstance(mod, LoRALinear):
                mod._a.to(dev)
                mod._b.to(dev)
        return self

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def fixed_device(self) -> bool:
        return self._fixed

    def train(self, mode: bool = True):
        super().train(mode)
        self._body.eval()
        return self

    def forward(self, batch: dict) -> torch.Tensor:
        ids = batch['prompt_ids'].long()
        mask = batch['prompt_mask'].to(dtype=self._proj.weight.dtype)
        emb_layer = self._body.get_input_embeddings()
        tok = emb_layer(ids).to(self._proj.weight.dtype)
        if self._soft_param is not None:
            sp = self._soft_param.to(device=tok.device, dtype=tok.dtype
            ).expand(ids.shape[0], -1, -1)
            tok = torch.cat([sp, tok], dim=1)
            ones = torch.ones(ids.shape[0], sp.shape[
                    1], device=tok.device, dtype=mask.dtype)
            mask = torch.cat([ones, mask], dim=1)
        attn_mask = (mask > 0.5).to(dtype=torch.long)
        out = self._body(
            inputs_embeds=tok, attention_mask=attn_mask, use_cache=False)
        h = out.last_hidden_state if hasattr(
            out, 'last_hidden_state') else out[0]
        w = mask.unsqueeze(-1)
        pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return self._proj(pooled.to(self._proj.weight.dtype))

    def copy(self):
        raise RuntimeError('HFTextBackbone cannot be deep-copied safely.')


def build_text_encoder(cfg: dict, prompt_hashes: list[str],
                       run_seed: int | None = None):
    """Build text encoder for model.llm_mode; None for mode='none'.

    ``run_seed`` is the active training seed; random feature banks use
    it so different seeds draw different banks (falls back to cfg seed).
    """
    m = cfg['model']
    mode = m['llm_mode']
    out_dim = int(m['d_model'])
    if mode == 'none':
        return None
    if mode == 'cache':
        allow_mock = bool(m['allow_toy_backbone'])
        eff_seed = int(run_seed) if run_seed is not None else int(
            cfg['_run_seed'] if '_run_seed' in cfg else cfg['seed'])
        return CachedTextBackbone(
            prompt_hashes, m['cache_npz_path'], out_dim, allow_mock,
            random_features=bool(m.get('cache_random_init', False)),
            seed=eff_seed,
            norm=str(m.get('cache_norm', 'none')),
            fit_hashes=list(m.get('cache_norm_fit_hashes', []) or []) or None,
        )
    if bool(m['allow_toy_backbone']):
        return ToyTextBackbone(m, True, mode == 'hf_lora')
    import importlib.util
    if importlib.util.find_spec('transformers') is None:
        raise RuntimeError(
            'transformers is required for llm_mode hf_frozen/hf_lora; install '
            'install in user env or enable allow_toy_backbone for demos.'
        )
    return HFTextBackbone(cfg, mode == 'hf_lora')


def tokenize_prompts(prompts: list[str], tokenizer, max_tokens: int):
    """Tokenize prompt strings with a Hugging Face tokenizer."""
    enc = tokenizer(
        list(prompts), padding=True, truncation=True,
        max_length=int(max_tokens), return_tensors='np',
    )
    ids = np.asarray(enc['input_ids'], dtype=np.int64)
    mask = np.asarray(enc['attention_mask'], dtype=np.int64)
    return ids, mask


def merge_cache_npz(base_path: str, extra_paths: list[str], out_path: str,
                    allow_mock: bool = False) -> dict:
    """Merge prompt caches into one npz, refusing conflicting vectors.

    ``base_path`` and ``extra_paths`` are npz caches with hashes/vectors.
    Shared hashes must agree within 1e-3 max abs diff, otherwise raise.
    Returns summary counts; never overwrites an existing ``out_path``.
    """
    from pathlib import Path
    import json
    dst = Path(out_path)
    if dst.exists():
        raise FileExistsError(f'Refusing to overwrite cache: {dst}')
    all_h, vecs, meta = [], [], {}
    seen = set()

    def _absorb(path):
        hs, vc, is_mock = load_cache_meta_vectors(str(path), allow_mock)
        if is_mock and not allow_mock:
            raise ValueError(f'Mock cache rejected: {path}')
        added = 0
        dups = 0
        for h, v in zip(hs, vc):
            if h in seen:
                idx = all_h.index(h)
                diff = float(np.max(np.abs(vecs[idx] - v)))
                if diff > 1e-3:
                    raise ValueError(
                        f'Conflicting vector for hash {h[:12]} '
                        f'(max abs diff {diff:.4f}) from {path}')
                dups += 1
                continue
            seen.add(h)
            all_h.append(h)
            vecs.append(v)
            added += 1
        return added, dups

    a0, d0 = _absorb(base_path)
    tot_add, tot_dup = a0, d0
    for p in extra_paths:
        a, d = _absorb(p)
        tot_add += a
        tot_dup += d
    vec = np.stack(vecs).astype(np.float32)
    dim = int(vec.shape[1])
    meta = {
        'mock': False, 'backend': 'merge', 'pooling': 'mean', 'dim': dim,
        'count': int(len(all_h)), 'sources': [str(base_path)] +
        [str(p) for p in extra_paths],
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dst,
        hashes=np.asarray(all_h),
        vectors=vec,
        meta=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    return {'count': len(all_h), 'added': tot_add, 'duplicates': tot_dup,
            'dim': dim, 'out': str(dst)}
