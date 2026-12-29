# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Non-LLM neural baseline models under a common unit-space interface."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.batch_types import ForecastBatch, ForecastOutput
from src.cov_fusion import assemble_concat_input
from src.models import BaseForecaster


def _finalize_unit(pred_u: torch.Tensor, u_max: float,
                   cap_mw: torch.Tensor) -> ForecastOutput:
    """Clip unit predictions and convert to MW consistently."""
    pred_u = pred_u.clamp(min=0.0, max=u_max)
    cap_col = cap_mw.unsqueeze(1)
    return ForecastOutput(
        pred_unit=pred_u, pred_mw=pred_u * cap_col,
        gate=torch.ones_like(pred_u), aux={},
    )


class DLinearCovBaseline(BaseForecaster):
    """
    DLinear trend-seasonal decomposition on history plus future covariate
    linear branch, outputting direct multi-horizon unit predictions.
    """

    def __init__(self, hist_steps: int, target_steps: int, n_cov: int,
                 moving_avg_kernel: int, u_max: float) -> None:
        """
        Initialize DLinear branches.

        Args:
            hist_steps (int): Historical power length L.
            target_steps (int): Forecast length S.
            n_cov (int): Number of future covariate channels C.
            moving_avg_kernel (int): Moving-average kernel size (made odd).
            u_max (float): Upper unit bound.
        """
        super().__init__()
        self._kernel = int(moving_avg_kernel) | 1
        self._u_max = float(u_max)
        self._trend_lin = nn.Linear(int(hist_steps), target_steps)
        self._seas_lin = nn.Linear(int(hist_steps), target_steps)
        self._cov_lin = nn.Linear(target_steps * n_cov, target_steps)

    def _moving_avg(self, x: torch.Tensor) -> torch.Tensor:
        """Centered moving average along time axis with replicate padding."""
        pad = (self._kernel - 1) // 2
        xp = F.pad(x.unsqueeze(1), (pad, pad), mode='replicate')
        return F.avg_pool1d(xp, self._kernel, stride=1).squeeze(1)

    def forward(self, batch: ForecastBatch) -> ForecastOutput:
        """Predict unit power from history decomposition and future cov."""
        x = batch.hist_power
        trend = self._moving_avg(x)
        seasonal = x - trend
        cov_flat = batch.fut_cov.reshape(batch.fut_cov.shape[0], -1)
        raw = (
            self._trend_lin(trend) + self._seas_lin(seasonal)
            + self._cov_lin(cov_flat)
        )
        return _finalize_unit(raw, self._u_max, batch.capacity_mw)


class PatchTSTBaseline(BaseForecaster):
    """
    Channel-independent time-patch Transformer over concatenated input I.
    """

    def __init__(self, total_len: int, target_steps: int, n_cov: int,
                 patch_len: int, stride: int, d_model: int, n_layers: int,
                 n_heads: int, dropout: float, u_max: float) -> None:
        """
        Initialize PatchTST baseline encoder and head.

        Args:
            total_len (int): Concatenated input length L+G+S.
            target_steps (int): Target length S.
            n_cov (int): Number of meteorological covariates C.
            patch_len (int): Patch token length.
            stride (int): Patch sliding stride.
            d_model (int): Transformer embedding width.
            n_layers (int): Encoder layer count.
            n_heads (int): Attention head count.
            dropout (float): Dropout probability.
            u_max (float): Upper unit prediction bound.
        """
        super().__init__()
        self._l_tot = int(total_len)
        self._patch = int(patch_len)
        self._stride = int(stride)
        self._n_ch = int(n_cov) + 1
        self._u_max = float(u_max)
        self._n_patch = max(
            1, (self._l_tot - self._patch) // self._stride + 1
        )
        self._patch_embed = nn.Linear(self._patch, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True,
        )
        self._encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self._ch_head = nn.Linear(d_model, target_steps)
        self._fuse_channels = nn.Linear(self._n_ch, 1)

    def forward(self, batch: ForecastBatch) -> ForecastOutput:
        """Encode patches per channel and fuse channel predictions."""
        b_sz = batch.hist_cov.shape[0]
        x_in = assemble_concat_input(
            batch.hist_power, batch.hist_cov, batch.fut_cov, self._l_tot
        )
        ch_seq = x_in.transpose(1, 2)  # (B, C+1, L_tot)
        need_len = (self._n_patch - 1) * self._stride + self._patch
        right_pad = max(0, need_len - ch_seq.shape[2])
        padded = F.pad(ch_seq, (0, right_pad), value=0.0)
        unfolded = padded.unfold(2, self._patch, self._stride)
        patches = unfolded[:, :, :self._n_patch, :]
        tok = self._patch_embed(
            patches.reshape(b_sz * self._n_ch, self._n_patch, self._patch)
        )
        enc = self._encoder(tok)
        per_ch = self._ch_head(enc.mean(dim=1)).view(b_sz, self._n_ch, -1)
        fused = self._fuse_channels(per_ch.transpose(1, 2)).squeeze(-1)
        return _finalize_unit(fused, self._u_max, batch.capacity_mw)


class ITransformerBaseline(BaseForecaster):
    """
    Inverted (variable-as-token) Transformer over the same I input layout.
    """

    def __init__(self, total_len: int, target_steps: int, n_cov: int,
                 d_model: int, n_layers: int, n_heads: int,
                 dropout: float, u_max: float) -> None:
        """
        Initialize iTransformer-style variable-token baseline.

        Args:
            total_len (int): Variable sequence length L+G+S.
            target_steps (int): Target output steps S.
            n_cov (int): Number of covariates C.
            d_model (int): Model token dimension.
            n_layers (int): Encoder layers.
            n_heads (int): Attention heads.
            dropout (float): Dropout probability.
            u_max (float): Upper unit prediction bound.
        """
        super().__init__()
        self._l_tot = int(total_len)
        self._n_ch = int(n_cov) + 1
        self._u_max = float(u_max)
        self._var_embed = nn.Linear(self._l_tot, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True,
        )
        self._encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self._proj = nn.Linear(d_model, target_steps)
        self._fuse_channels = nn.Linear(self._n_ch, 1)

    def forward(self, batch: ForecastBatch) -> ForecastOutput:
        """Encode variables as tokens and fuse target predictions."""
        x_in = assemble_concat_input(
            batch.hist_power, batch.hist_cov, batch.fut_cov, self._l_tot
        )
        tok = self._var_embed(x_in.transpose(1, 2))
        enc = self._encoder(tok)
        per_ch = self._proj(enc)
        fused = self._fuse_channels(per_ch.transpose(1, 2)).squeeze(-1)
        return _finalize_unit(fused, self._u_max, batch.capacity_mw)


class BiLSTMCovBaseline(BaseForecaster):
    """
    Bi-LSTM encoder baseline supporting direct or recursive multi-step mode.

    Direct mode avoids mixing autoregressive accumulation error into model
    comparisons; recursive=True emulates paper-style rolling prediction.
    """

    def __init__(self, hist_steps: int, target_steps: int, n_cov: int,
                 hidden_size: int, n_layers: int, recursive: bool,
                 u_max: float) -> None:
        """
        Initialize Bi-LSTM baseline.

        Args:
            hist_steps (int): Historical input length L.
            target_steps (int): Target steps S.
            n_cov (int): Number of covariate channels C.
            hidden_size (int): LSTM hidden size per direction.
            n_layers (int): Number of LSTM layers.
            recursive (bool): If True, roll forward using future covariates
                and last predicted unit power.
            u_max (float): Upper unit prediction bound.
        """
        super().__init__()
        self._s = int(target_steps)
        self._recursive = bool(recursive)
        self._u_max = float(u_max)
        self._lstm = nn.LSTM(
            input_size=n_cov + 1, hidden_size=hidden_size, num_layers=n_layers,
            batch_first=True, bidirectional=True,
        )
        self._head = nn.Linear(2 * hidden_size, target_steps)
        self._roll_head = nn.Linear(2 * hidden_size + n_cov + 1, 1)

    def forward(self, batch: ForecastBatch) -> ForecastOutput:
        """Predict unit curve via Bi-LSTM encoder."""
        seq = torch.cat(
            [batch.hist_cov, batch.hist_power.unsqueeze(-1)], dim=-1
        )
        _, (h_n, _) = self._lstm(seq)
        enc_feat = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        if not self._recursive:
            raw = self._head(enc_feat)
            return _finalize_unit(raw, self._u_max, batch.capacity_mw)
        preds = []
        last_u = batch.hist_power[:, -1]
        for t_step in range(self._s):
            step_in = torch.cat([
                enc_feat, last_u.unsqueeze(-1), batch.fut_cov[:, t_step, :]
            ], dim=-1)
            next_u = self._roll_head(step_in).squeeze(-1)
            next_u = next_u.clamp(0.0, self._u_max)
            preds.append(next_u)
            last_u = next_u
        stacked = torch.stack(preds, dim=1)
        return _finalize_unit(stacked, self._u_max, batch.capacity_mw)
