# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Pluggable meteorological covariate fusion modules (OOP)."""

import copy
import math
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_pos(seq_len: int, dim: int,
                    device: torch.device) -> torch.Tensor:
    """Build parameter-free sinusoidal position encoding (1, seq_len, dim)."""
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    half = dim // 2
    arange_h = torch.arange(half, dtype=torch.float32, device=device)
    div = torch.exp(-math.log(10000.0) * arange_h / max(half, 1))
    angles = positions[:, None] * div[None, :]
    pe = torch.zeros(1, seq_len, dim, device=device)
    pe[0, :, 0:2 * half:2] = torch.sin(angles)
    pe[0, :, 1:2 * half:2] = torch.cos(angles)
    if dim % 2 == 1:
        pe[0, :, -1] = torch.sin(positions * div[-1])
    return pe


def assemble_concat_input(hist_power: torch.Tensor,
                          hist_cov: torch.Tensor,
                          fut_cov: torch.Tensor,
                          total_len: int) -> torch.Tensor:
    """
    Build main-paper concatenated input I of shape (B, total_len, C+1).

    Historical power is followed by zero padding up to total_len; covariates
    concatenate history and future segments and repeat the last weather row
    if an explicit gap G>0 extends total_len.

    Args:
        hist_power (torch.Tensor): Historical power in model input space (B, L).
        hist_cov (torch.Tensor): History covariates (B, L, C).
        fut_cov (torch.Tensor): Future target-window covariates (B, S, C).
        total_len (int): Target total sequence length L+G+S.

    Returns:
        torch.Tensor: Concatenated input (B, total_len, C+1).
    """
    l_tot = int(total_len)
    cov_full = torch.cat([hist_cov, fut_cov], dim=1)
    if cov_full.shape[1] < l_tot:
        extra = l_tot - cov_full.shape[1]
        tail = cov_full[:, -1:, :].expand(-1, extra, -1)
        cov_full = torch.cat([cov_full, tail], dim=1)
    cov_full = cov_full[:, :l_tot, :]
    pad_w = max(0, l_tot - hist_power.shape[1])
    power_pad = F.pad(hist_power, (0, pad_w), value=0.0)
    power_pad = power_pad[:, :l_tot].unsqueeze(-1)
    return torch.cat([cov_full, power_pad], dim=-1)


class CovariateFusionModule(nn.Module, ABC):
    """
    Abstract target-context producer from history and future covariates.

    Subclasses take (B, L) unit-space history power, (B, L, C) history
    covariates, (B, S, C) future covariates and (B, S) physical prior unit
    curve, and return target context (B, S, d_model) plus diagnostics.

    Attributes:
        _d_out: Output feature width.
    """

    def __init__(self, d_out: int) -> None:
        """
        Initialize output dimension attribute.

        Args:
            d_out (int): Output channel width d_model.
        """
        super().__init__()
        self._d_out = int(d_out)

    @property
    def d_out(self) -> int:
        """Return output feature width."""
        return self._d_out

    @abstractmethod
    def forward(
            self, hist_power: torch.Tensor, hist_cov: torch.Tensor,
            fut_cov: torch.Tensor, prior_unit: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute target-step context and attention diagnostics.

        Args:
            hist_power (torch.Tensor): Unit historical power (B, L).
            hist_cov (torch.Tensor): History covariates (B, L, C).
            fut_cov (torch.Tensor): Future covariates (B, S, C).
            prior_unit (torch.Tensor): Prior baseline unit curve (B, S).

        Returns:
            tuple: (context (B, S, d_out), info dict of tensors).
        """
        raise NotImplementedError

    def copy(self) -> 'CovariateFusionModule':
        """Return a deep copy of this module."""
        return copy.deepcopy(self)


class IdentityCovFusion(CovariateFusionModule):
    """
    Ablation module without explicit cross-covariate attention.

    Projects future covariates and prior curve directly to context space.
    """

    def __init__(self, n_cov: int, d_model: int) -> None:
        """
        Initialize direct projection layers.

        Args:
            n_cov (int): Number of covariate channels C.
            d_model (int): Output context width.
        """
        super().__init__(d_model)
        self._cov_proj = nn.Linear(n_cov, d_model)
        self._prior_proj = nn.Linear(1, d_model)
        self._norm = nn.LayerNorm(d_model)

    def forward(
            self, hist_power: torch.Tensor, hist_cov: torch.Tensor,
            fut_cov: torch.Tensor, prior_unit: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Project future covariates directly (ignores cross-channel attention).

        Args:
            hist_power (torch.Tensor): Unused placeholder history power (B, L).
            hist_cov (torch.Tensor): Unused placeholder history cov (B, L, C).
            fut_cov (torch.Tensor): Future covariates (B, S, C).
            prior_unit (torch.Tensor): Prior curve (B, S).

        Returns:
            tuple: Context (B, S, d_model) and entropy placeholder dict.
        """
        ctx = self._cov_proj(fut_cov) + self._prior_proj(
            prior_unit.unsqueeze(-1)
        )
        out = self._norm(ctx)
        batch_size = out.shape[0]
        info = {'attn_norm_entropy': torch.ones(batch_size, device=out.device)}
        return out, info


class LegacyChannelAttention(CovariateFusionModule):
    """
    Main-paper style channel attention (Eq. 8-15, length-bound weights).

    Concatenates Z_{1:L+G+S} with power padded by zeros after L history steps,
    projects time axis per head into head_dim, computes (C+1)x(C+1) attention,
    and projects back with W^O. Parameter shapes bind total sequence length,
    matching the structural limitation of the main paper.
    """

    def __init__(self, n_cov: int, hist_steps: int, gap_steps: int,
                 target_steps: int, d_model: int, n_heads: int,
                 attn_scale_init: float) -> None:
        """
        Initialize length-bound channel attention layers.

        Args:
            n_cov (int): Number of covariate channels C.
            hist_steps (int): L history steps.
            gap_steps (int): G gap steps.
            target_steps (int): S target steps.
            d_model (int): Total attention width d_m.
            n_heads (int): Attention heads n_H.
            attn_scale_init (float): Initial attention logit multiplier.
        """
        super().__init__(d_model)
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads.')
        self._c = int(n_cov) + 1
        self._l_tot = int(hist_steps + gap_steps + target_steps)
        self._s = int(target_steps)
        self._heads = int(n_heads)
        self._head_dim = d_model // n_heads
        self._d_model = int(d_model)
        self._q_linears = nn.ModuleList([
            nn.Linear(self._l_tot, self._head_dim, bias=False)
            for _ in range(self._heads)
        ])
        self._k_linears = nn.ModuleList([
            nn.Linear(self._l_tot, self._head_dim, bias=False)
            for _ in range(self._heads)
        ])
        self._v_linears = nn.ModuleList([
            nn.Linear(self._l_tot, self._head_dim, bias=False)
            for _ in range(self._heads)
        ])
        self._w_o = nn.Parameter(torch.empty(self._d_model, self._l_tot))
        nn.init.xavier_uniform_(self._w_o)
        self._log_scale = nn.Parameter(
            torch.tensor(math.log(max(float(attn_scale_init), 1e-3)))
        )
        self._out_proj = nn.Linear(self._c, d_model)

    def mix_full(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply paper Eq. (9)-(15) channel attention to full input sequence.

        Args:
            x_in (torch.Tensor): Full concatenated input (B, L_tot, C+1).

        Returns:
            tuple: (mixed sequence, mean channel weights (B, C+1, C+1)).
        """
        x_t = x_in.transpose(1, 2)  # (B, C+1, L_tot)
        head_outs = []
        attn_list = []
        scale = torch.exp(self._log_scale).clamp(min=0.05, max=20.0)
        for h in range(self._heads):
            q = self._q_linears[h](x_t)
            k = self._k_linears[h](x_t)
            v = self._v_linears[h](x_t)
            scores = torch.matmul(q, k.transpose(1, 2)) * scale / math.sqrt(
                self._head_dim
            )
            weights = torch.softmax(scores, dim=-1)
            attn_list.append(weights)
            head_outs.append(torch.matmul(weights, v))
        merged = torch.cat(head_outs, dim=-1)  # (B, C+1, d_m)
        full_mix = torch.matmul(merged, self._w_o).transpose(1, 2)
        mean_attn = torch.stack(attn_list, dim=1).mean(dim=1)
        return full_mix, mean_attn

    def forward(
            self, hist_power: torch.Tensor, hist_cov: torch.Tensor,
            fut_cov: torch.Tensor, prior_unit: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute legacy channel attention and return target-slice context.

        Args:
            hist_power (torch.Tensor): Historical unit power (B, L).
            hist_cov (torch.Tensor): History covariates (B, L, C).
            fut_cov (torch.Tensor): Future covariates (B, S, C).
            prior_unit (torch.Tensor): Unused prior placeholder (B, S).

        Returns:
            tuple: (context (B, S, d_model), attention entropy info).
        """
        del prior_unit
        x_in = assemble_concat_input(
            hist_power, hist_cov, fut_cov, self._l_tot
        )
        full_mix, mean_attn = self.mix_full(x_in)
        target_mix = full_mix[:, self._l_tot - self._s:, :]
        out = self._out_proj(target_mix)
        ent = -(
            mean_attn.clamp_min(1e-12).log() * mean_attn
        ).sum(dim=-1).mean(dim=-1) / math.log(max(self._c, 2))
        return out, {'attn_norm_entropy': ent}


class TimeAlignedCovFusion(CovariateFusionModule):
    """
    TALCA: time-aligned, lag-aware covariate interaction module.

    Design goals relative to the main paper:
      1. Never pad future power with zeros into attention keys; future power
         is unknown and represented only by the physical prior baseline.
      2. Query tokens correspond to concrete future target times carrying
         their weather covariates and clear-sky baseline prior.
      3. Local future weather context uses a banded offset window with
         learnable relative-offset bias to capture lead/lag weather effects.
      4. Cross-time coupling queries attend to historical weather-power
         coupling patch tokens with a learnable attention temperature,
         producing normalized attention entropy diagnostics.

    Parameter shapes depend only on d_model, never on L or S.
    """

    def __init__(self, n_cov: int, d_model: int, n_heads: int,
                 patch_len: int, local_radius_steps: int,
                 attn_scale_init: float, dropout: float) -> None:
        """
        Initialize TALCA layers and temperature parameters.

        Args:
            n_cov (int): Number of meteorological covariates C.
            d_model (int): Token feature width.
            n_heads (int): Number of attention heads.
            patch_len (int): History patch pooling width (in steps).
            local_radius_steps (int): Half-width R of local weather window.
            attn_scale_init (float): Initial inverse-temperature multiplier.
            dropout (float): Dropout probability in attention.
        """
        super().__init__(d_model)
        self._patch_len = int(patch_len)
        self._radius = int(local_radius_steps)
        self._d_model = int(d_model)
        self._heads = int(n_heads)
        self._hist_cov_proj = nn.Linear(n_cov, d_model)
        self._hist_power_proj = nn.Linear(1, d_model)
        self._hist_key_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self._fut_cov_proj = nn.Linear(n_cov, d_model)
        self._prior_proj = nn.Linear(1, d_model)
        self._offset_bias = nn.Embedding(2 * self._radius + 1, n_heads)
        nn.init.zeros_(self._offset_bias.weight)
        self._local_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self._couple_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self._log_scale = nn.Parameter(
            torch.tensor(math.log(max(float(attn_scale_init), 1e-3)))
        )
        self._norm1 = nn.LayerNorm(d_model)
        self._norm2 = nn.LayerNorm(d_model)
        self._norm3 = nn.LayerNorm(d_model)
        self._ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * d_model, d_model),
        )
        self._drop = nn.Dropout(dropout)

    def _banded_mask(self, s_len: int, batch_size: int,
                     device: torch.device) -> torch.Tensor:
        """Build (B*H, S, S) additive mask with offset bias and band limit."""
        idx = torch.arange(s_len, device=device)
        rel = idx[:, None] - idx[None, :]  # (S, S) query - key
        rel_clamped = rel.clamp(-self._radius, self._radius)
        bias = self._offset_bias(rel_clamped + self._radius)  # (S,S,H)
        bias = bias.permute(2, 0, 1).contiguous()  # (H,S,S)
        forbidden = torch.zeros(s_len, s_len, device=device)
        forbidden[rel.abs() > self._radius] = float('-inf')
        mask = bias + forbidden[None, :, :]
        exp_shape = (batch_size, self._heads, s_len, s_len)
        expanded = mask.unsqueeze(0).expand(*exp_shape)
        return expanded.reshape(batch_size * self._heads, s_len, s_len)

    def forward(
            self, hist_power: torch.Tensor, hist_cov: torch.Tensor,
            fut_cov: torch.Tensor, prior_unit: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute future-target context from aligned weather and coupling.

        Args:
            hist_power (torch.Tensor): Historical unit power (B, L).
            hist_cov (torch.Tensor): Historical covariates (B, L, C).
            fut_cov (torch.Tensor): Future covariates (B, S, C).
            prior_unit (torch.Tensor): Future physical baseline curve (B, S).

        Returns:
            tuple: Context (B, S, d_model) and attention entropy diagnostics.
        """
        b_sz, l_len, _ = hist_cov.shape
        s_len = fut_cov.shape[1]
        device = fut_cov.device

        hist_tok = (
            self._hist_cov_proj(hist_cov)
            + self._hist_power_proj(hist_power.unsqueeze(-1))
            + _sinusoidal_pos(l_len, self._d_model, device)
        )
        if l_len >= self._patch_len:
            pooled = F.avg_pool1d(
                hist_tok.transpose(1, 2), kernel_size=self._patch_len,
                stride=self._patch_len
            ).transpose(1, 2)
        else:
            pooled = hist_tok
        n_h = pooled.shape[1]
        pos_h = _sinusoidal_pos(n_h, self._d_model, device)
        k_ctx = self._hist_key_proj(pooled + pos_h)

        q_fut = (
            self._fut_cov_proj(fut_cov)
            + self._prior_proj(prior_unit.unsqueeze(-1))
            + _sinusoidal_pos(s_len, self._d_model, device)
        )
        mask_local = self._banded_mask(s_len, b_sz, device)
        local_out, _ = self._local_attn(
            q_fut, q_fut, q_fut, attn_mask=mask_local, need_weights=False
        )
        q_ctx = self._norm1(q_fut + self._drop(local_out))

        # Scale Q and K explicitly by learnable temperature multiplier.
        scale = torch.exp(self._log_scale).clamp(min=0.05, max=20.0)
        couple_out, attn_w = self._couple_attn(
            q_ctx * scale, k_ctx, k_ctx, need_weights=True,
            average_attn_weights=True
        )
        out = self._norm2(q_ctx + self._drop(couple_out))
        out = self._norm3(out + self._drop(self._ffn(out)))
        ent = -(
            attn_w.clamp_min(1e-12).log() * attn_w
        ).sum(dim=-1).mean(dim=-1) / math.log(max(n_h, 2))
        info = {'attn_norm_entropy': ent}  # (B,) per-sample normalized entropy
        return out, info
