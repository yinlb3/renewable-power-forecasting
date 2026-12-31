# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Unified NWP + LLM-scenario fusion model with zero-init condition gate."""

import copy

import torch
import torch.nn as nn

from .backbones import build_text_encoder, cache_vector_dim
from .encoders import build_num_encoder
from .param_match import TransformerParamMatcher


class NwpLlmForecaster(nn.Module):
    """Cross-station shared forecaster with pluggable numerical/LLM branches.

    forward(batch) -> (B, L) unit-scale power predictions. When gate_init=0
    and film mode is used, step-0 output equals the numerical-only branch
    (zero-initialization protection, CoRA-style condition gate).
    """

    def __init__(self, cfg: dict, x_dim: int, site_dim: int, horizon_len: int,
                 prompt_hashes: list[str],
                 run_seed: int | None = None) -> None:
        super().__init__()
        self._d = int(cfg['model']['d_model'])
        self._llm_mode = str(cfg['model']['llm_mode'])
        self._inject = str(cfg['site']['inject_mode'])
        self._use_site = bool(cfg['site']['use_local_features'])
        self._llm = build_text_encoder(cfg, prompt_hashes, run_seed)
        self._enc = build_num_encoder(cfg, x_dim, horizon_len)
        self._head = nn.Sequential(
            nn.Linear(self._d, self._d), nn.SiLU(),
            nn.Linear(self._d, 1),
        )
        self._site_proj = nn.Sequential(
            nn.Linear(
                site_dim,
                self._d,
            ), nn.SiLU(), nn.Linear(self._d, self._d),
        )
        if self._llm is not None and self._inject == 'film':
            self._film = nn.Linear(self._d, 2 * self._d)
            self._gate = nn.Parameter(
                torch.full((1, 1, self._d), float(cfg['model']['gate_init']))
            )
        if self._llm is not None and self._inject == 'concat':
            extra = self._d + (site_dim if self._use_site else 0)
            self._concat_proj = nn.Linear(self._d + extra, self._d)
        self._no_llm_match_info = {}
        if self._llm is None:
            self._extra_num = self._build_no_llm_encoder(
                cfg, int(site_dim))

    @staticmethod
    def _count_params(module: nn.Module) -> int:
        """Count trainable parameters in one module subtree."""
        return int(sum(p.numel() for p in module.parameters()
                       if p.requires_grad))

    def _estimate_cache_side_params(self, cfg: dict, site_dim: int) -> int:
        """Estimate trainable params of the cache LLM branch + fusion."""
        d = self._d
        c_cfg = cfg['model']
        path = str(c_cfg['cache_npz_path'])
        dim = cache_vector_dim(path)
        total = dim * d + d
        inject = str(cfg['site']['inject_mode'])
        if inject == 'film':
            total += d * (2 * d) + 2 * d
            total += d
        else:
            extra = d + (int(site_dim) if self._use_site else 0)
            total += (d + extra) * d + d
        return int(total)

    def _build_no_llm_encoder(self, cfg: dict, site_dim: int
    ) -> nn.TransformerEncoder:
        """Build NoLLM Transformer, optionally matching trainable params."""
        m_cfg = cfg['model']
        d, nhead = self._d, int(m_cfg['n_heads'])
        max_layers = int(m_cfg['no_llm_layers'])
        match = bool(m_cfg.get('no_llm_match_params', False))
        ref_mode = str(m_cfg.get('no_llm_ref_mode', 'cache'))
        if match and ref_mode == 'cache':
            base = (self._count_params(self._enc)
                    + self._count_params(self._head)
                    + self._count_params(self._site_proj))
            target_extra = self._estimate_cache_side_params(cfg, site_dim)
            matcher = TransformerParamMatcher(
                d, nhead, max_layers, float(m_cfg['dropout']))
            enc, info = matcher.build(target_extra)
            info['base_params'] = base
            info['target_total'] = base + target_extra
            info['achieved_total'] = base + info['achieved_extra']
            self._no_llm_match_info = info
            return enc
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=4 * d,
            batch_first=True, dropout=float(m_cfg['dropout']),
        )
        return nn.TransformerEncoder(
            layer, num_layers=max_layers, enable_nested_tensor=False)

    @property
    def llm_branch(self):
        """Underlying text encoder module (or None for NoLLM)."""
        return self._llm

    @property
    def no_llm_match_info(self) -> dict:
        """Parameter matching diagnostics for NoLLM (empty otherwise)."""
        return dict(self._no_llm_match_info)

    def forward(self, batch: dict) -> torch.Tensor:
        """Run forward pass on batch dict, returning (B, L) predictions."""
        h_num = self._enc(batch['x'])
        if self._llm is None:
            h = self._extra_num(h_num)
        else:
            e_llm = self._llm(batch).unsqueeze(1)
            s_proj = self._site_proj(
                batch['site'],
            ).unsqueeze(1) if self._use_site else 0.0
            if self._inject == 'film':
                ctx = e_llm + (s_proj if self._use_site else 0.0)
                fd = self._film.weight.dtype
                fs, fb = self._film(ctx.to(dtype=fd)).chunk(2, dim=-1)
                fs = fs.to(dtype=h_num.dtype)
                fb = fb.to(dtype=h_num.dtype)
                h = (1.0 + self._gate * fs) * h_num + self._gate * fb
            else:
                parts = [h_num, e_llm.expand(-1, h_num.shape[1], -1)]
                if self._use_site:
                    parts.append(
                        batch['site'].unsqueeze(
                            1,
                        ).expand(-1, h_num.shape[1], -1),
                    )
                merged = torch.cat(parts, dim=-1)
                h = self._concat_proj(merged)
        out = self._head(h).squeeze(-1)
        return out

    def copy(self):
        return copy.deepcopy(self)
