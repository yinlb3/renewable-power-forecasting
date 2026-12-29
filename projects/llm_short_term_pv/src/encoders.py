# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Pluggable numerical NWP sequence encoders returning (B, L, d_model)."""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal(n_pos: int, dim: int, device, dtype) -> torch.Tensor:
    """Return (1, n_pos, dim) sinusoidal positional encoding."""
    pos = torch.arange(n_pos, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / max(dim, 2))
    )
    pe = torch.zeros(1, n_pos, dim, device=device, dtype=dtype)
    pe[0, :, 0::2] = torch.sin(pos * div)
    pe[0, :, 1::2] = torch.cos(pos * div[:pe[0, :, 1::2].shape[-1]])
    return pe


class PatchAttnEncoder(nn.Module):
    """Shared local patch projection followed by global self-attention."""

    def __init__(self, in_dim: int, d_model: int, n_heads: int, n_layers: int,
                 dropout: float, patch_len: int, stride: int) -> None:
        super().__init__()
        self._in_dim = int(in_dim)
        self._d_model = int(d_model)
        self._p_len = max(int(patch_len), 1)
        self._stride = max(int(stride), 1)
        self._proj = nn.Conv1d(
            self._in_dim,
            self._d_model,
            self._p_len,
            self._stride,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self._d_model, nhead=int(
                n_heads,
            ), dim_feedforward=4 * self._d_model,
            dropout=float(dropout), batch_first=True, norm_first=True,
        )
        self._enc = nn.TransformerEncoder(
            layer, num_layers=int(n_layers), enable_nested_tensor=False)
        self._norm = nn.LayerNorm(self._d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, L, F) to (B, L, d_model) contextual embeddings."""
        L = x.shape[1]
        tok = self._proj(x.transpose(1, 2)).transpose(1, 2)
        tok = tok + _sinusoidal(
            tok.shape[1],
            self._d_model,
            x.device,
            tok.dtype,
        )
        h = self._enc(tok)
        up = F.interpolate(
            h.transpose(1, 2),
            size=L,
            mode='linear',
            align_corners=False,
        )
        return self._norm(up.transpose(1, 2))

    def copy(self):
        return copy.deepcopy(self)


class CrossVarEncoder(nn.Module):
    """Cross-variable attention encoder preserving per-time outputs."""

    def __init__(self, in_dim: int, horizon_len: int, d_model: int,
                 n_heads: int, n_layers: int, dropout: float) -> None:
        super().__init__()
        self._f = int(in_dim)
        self._l = int(horizon_len)
        self._d = int(d_model)
        self._var_in = nn.Linear(self._l, self._d)
        layer = nn.TransformerEncoderLayer(
            d_model=self._d, nhead=int(n_heads), dim_feedforward=4 * self._d,
            dropout=float(dropout), batch_first=True, norm_first=True,
        )
        self._var_enc = nn.TransformerEncoder(
            layer, num_layers=int(n_layers), enable_nested_tensor=False)
        self._var_head = nn.Linear(self._d, self._l)
        self._local_proj = nn.Linear(self._f, self._d)
        self._norm = nn.LayerNorm(self._d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, L, F) to (B, L, d_model) with cross-variable context."""
        xt = x.transpose(1, 2)
        vtok = self._var_in(xt)
        vh = self._var_enc(vtok)
        rec = self._var_head(vh).transpose(1, 2)
        loc = self._local_proj(x)
        return self._norm(loc + 0.1 * self._local_proj(rec))

    def copy(self):
        return copy.deepcopy(self)


class GdnSsmEncoder(nn.Module):
    """Gated state-space inspired recurrent encoder (pure PyTorch GRU+gates)."""

    def __init__(self, in_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self._d = int(d_model)
        self._in = nn.Linear(int(in_dim), self._d)
        self._gru = nn.GRU(self._d, self._d, num_layers=1, batch_first=True)
        self._gate = nn.Linear(self._d, self._d)
        self._norm = nn.LayerNorm(self._d)
        self._drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, L, F) to (B, L, d_model) via gated recurrent states."""
        z = self._in(x)
        h, _ = self._gru(z)
        gate = torch.sigmoid(self._gate(z))
        out = gate * h + (1.0 - gate) * z
        return self._norm(self._drop(out))

    def copy(self):
        return copy.deepcopy(self)


def build_num_encoder(cfg: dict, in_dim: int, horizon_len: int) -> nn.Module:
    """Factory for model.num_encoder_type (raises on unknown type)."""
    m = cfg['model']
    kind = m['num_encoder_type']
    if kind == 'patch_attn':
        return PatchAttnEncoder(
            in_dim, m['d_model'], m['n_heads'], m['n_layers'], m['dropout'],
            m['context_patch_len'], m['context_patch_stride'],
        )
    if kind == 'cross_var_attn':
        return CrossVarEncoder(
            in_dim, horizon_len, m['d_model'], m['n_heads'], m['n_layers'],
            m['dropout'],
        )
    if kind == 'gdn_ssm':
        return GdnSsmEncoder(in_dim, m['d_model'], m['dropout'])
    raise ValueError(f'Unknown model.num_encoder_type: {kind}')
