# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Unified NWP + LLM-scenario fusion model with zero-init condition gate."""

import copy

import torch
import torch.nn as nn

from .backbones import build_text_encoder
from .encoders import build_num_encoder


class NwpLlmForecaster(nn.Module):
    """Cross-station shared forecaster with pluggable numerical/LLM branches.

    forward(batch) -> (B, L) unit-scale power predictions. When gate_init=0
    and film mode is used, step-0 output equals the numerical-only branch
    (zero-initialization protection, CoRA-style condition gate).
    """

    def __init__(self, cfg: dict, x_dim: int, site_dim: int, horizon_len: int,
                 prompt_hashes: list[str]) -> None:
        super().__init__()
        self._d = int(cfg['model']['d_model'])
        self._llm_mode = str(cfg['model']['llm_mode'])
        self._inject = str(cfg['site']['inject_mode'])
        self._use_site = bool(cfg['site']['use_local_features'])
        self._llm = build_text_encoder(cfg, prompt_hashes)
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
        if self._llm is None:
            layer = nn.TransformerEncoderLayer(
                d_model=self._d, nhead=int(cfg['model']['n_heads']),
                dim_feedforward=4 * self._d, batch_first=True, dropout=0.0,
            )
            self._extra_num = nn.TransformerEncoder(
                layer, num_layers=int(cfg['model']['n_layers']),
                enable_nested_tensor=False,
            )

    @property
    def llm_branch(self):
        """Underlying text encoder module (or None for NoLLM)."""
        return self._llm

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
                fs, fb = self._film(ctx).chunk(2, dim=-1)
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
