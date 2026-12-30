# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Deep-learning-only baselines (PatchTST, CrossVar, Time-LLM prototype)."""

import copy

import torch
import torch.nn as nn


class PatchTSTBaseline(nn.Module):
    """Patch-based time-series Transformer baseline (NWP sequence inputs)."""

    def __init__(self, cfg: dict, x_dim: int, horizon_len: int,
                 site_dim: int = 0) -> None:
        super().__init__()
        m = cfg['model']
        self._d = int(m['d_model'])
        self._plen = max(int(m['context_patch_len']), 1)
        self._stride = max(int(m['context_patch_stride']), 1)
        self._patch_in = self._plen * int(x_dim)
        self._use_site = bool(
            site_dim > 0 and cfg['site']['use_local_features'])
        self._site_proj = (nn.Linear(int(site_dim), self._d)
                           if self._use_site else None)
        self._embed = nn.Linear(self._patch_in, self._d)
        layer = nn.TransformerEncoderLayer(
            d_model=self._d, nhead=int(m['n_heads']),
            dim_feedforward=4 * self._d, dropout=float(m['dropout']),
            batch_first=True, norm_first=True,
        )
        self._enc = nn.TransformerEncoder(
            layer, num_layers=int(m['n_layers']), enable_nested_tensor=False)
        # Compute patch count for exact linear head input size.
        n_patch = (int(horizon_len) - self._plen) // self._stride + 1
        self._n_patch = max(n_patch, 1)
        self._head = nn.Linear(self._n_patch * self._d, int(horizon_len))

    def forward(self, batch: dict) -> torch.Tensor:
        x = batch['x']
        patches = x.unfold(1, self._plen, self._stride)
        b, n_p, f, p = patches.shape
        if n_p != self._n_patch:
            patches = patches[:, :self._n_patch]
        tok = self._embed(
            patches.permute(0, 1, 3, 2).reshape(b, self._n_patch, -1),
        )
        h = self._enc(tok)
        if self._site_proj is not None:
            h = h + self._site_proj(batch['site']).unsqueeze(1)
        return self._head(h.reshape(b, -1))

    def copy(self):
        return copy.deepcopy(self)


class CrossVarBaseline(nn.Module):
    """Inverted cross-variable attention baseline (iTransformer style)."""

    def __init__(self, cfg: dict, x_dim: int, horizon_len: int,
                 site_dim: int = 0) -> None:
        super().__init__()
        m = cfg['model']
        self._d = int(m['d_model'])
        self._f = int(x_dim)
        self._l = int(horizon_len)
        self._site_proj = (nn.Linear(int(site_dim), self._d)
                           if (site_dim > 0
                               and cfg['site']['use_local_features']) else None)
        self._in = nn.Linear(self._l, self._d)
        layer = nn.TransformerEncoderLayer(
            d_model=self._d, nhead=int(m['n_heads']),
            dim_feedforward=4 * self._d, dropout=float(m['dropout']),
            batch_first=True, norm_first=True,
        )
        self._enc = nn.TransformerEncoder(
            layer, num_layers=int(m['n_layers']), enable_nested_tensor=False)
        self._head = nn.Linear(self._f * self._d, self._l)

    def forward(self, batch: dict) -> torch.Tensor:
        x = batch['x'].transpose(1, 2)
        h = self._enc(self._in(x))
        if self._site_proj is not None:
            h = h + self._site_proj(batch['site']).unsqueeze(1)
        return self._head(h.reshape(x.shape[0], -1))

    def copy(self):
        return copy.deepcopy(self)


class TimeReprogBaseline(nn.Module):
    """Time-LLM-style prototype reprogramming baseline (pure PyTorch).

    Reprograms NWP patches against a learnable text-prototype bank with
    cross-attention; explicitly documented as an in-house reprogramming
    baseline rather than official Time-LLM source code.
    """

    def __init__(self, cfg: dict, x_dim: int, horizon_len: int,
                 n_proto: int = 16, site_dim: int = 0) -> None:
        super().__init__()
        m = cfg['model']
        self._d = int(m['d_model'])
        self._plen = max(int(m['context_patch_len']), 1)
        self._stride = max(int(m['context_patch_stride']), 1)
        self._l = int(horizon_len)
        self._site_proj = (nn.Linear(int(site_dim), self._d)
                           if (site_dim > 0
                               and cfg['site']['use_local_features']) else None)
        self._embed = nn.Linear(self._plen * int(x_dim), self._d)
        self._proto = nn.Parameter(torch.randn(int(n_proto), self._d) * 0.02)
        self._attn = nn.MultiheadAttention(
            self._d, num_heads=int(m['n_heads']), batch_first=True,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self._d, nhead=int(m['n_heads']),
            dim_feedforward=4 * self._d, dropout=0.0, batch_first=True,
        )
        self._enc = nn.TransformerEncoder(
            layer, num_layers=1, enable_nested_tensor=False)
        n_patch = max((self._l - self._plen) // self._stride + 1, 1)
        self._head = nn.Linear(n_patch * self._d, self._l)

    def forward(self, batch: dict) -> torch.Tensor:
        x = batch['x']
        patches = x.unfold(1, self._plen, self._stride)
        b = x.shape[0]
        tok = self._embed(
            patches.permute(0, 1, 3, 2).reshape(b, -1, self._plen * x.shape[2]),
        )
        proto = self._proto.unsqueeze(0).expand(b, -1, -1)
        rep, _ = self._attn(tok, proto, proto, need_weights=False)
        h = self._enc(tok + rep)
        if self._site_proj is not None:
            h = h + self._site_proj(batch['site']).unsqueeze(1)
        return self._head(h.reshape(b, -1))

    def copy(self):
        return copy.deepcopy(self)
