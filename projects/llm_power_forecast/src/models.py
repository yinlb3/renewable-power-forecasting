# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Core forecasting models: paper reproduction and modular scenario LLM."""

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from src.batch_types import ForecastBatch, ForecastOutput
from src.cov_fusion import CovariateFusionModule, LegacyChannelAttention
from src.cov_fusion import assemble_concat_input
from src.prompting import PromptModule, ScenarioProfiler
from src.reprogram import PatchReprogrammer

if TYPE_CHECKING:
    from src.backbones import HFLLMBackbone, NonLLMTransformerBackbone


class BaseForecaster(nn.Module, ABC):
    """Abstract forecaster mapping ForecastBatch to ForecastOutput."""

    @abstractmethod
    def forward(self, batch: ForecastBatch) -> ForecastOutput:
        """
        Predict future power for a batch of samples.

        Args:
            batch (ForecastBatch): Input batch on model device.

        Returns:
            ForecastOutput: Predictions in capacity-unit and MW spaces.
        """
        raise NotImplementedError

    def metadata(self) -> dict:
        """
        Return JSON-serializable model provenance metadata.

        Returns:
            dict: Model class and component tags.
        """
        return {'model_class': type(self).__name__}

    def copy(self) -> 'BaseForecaster':
        """
        Return a deep copy of the model (prefer calling on CPU instance).

        Returns:
            BaseForecaster: Deep copy.
        """
        return copy.deepcopy(self)


class PaperTimeLLMModel(BaseForecaster):
    """
    Standalone reproduction of the main paper's cov-attention Time-LLM.

    Pipeline (PDF p.2-4, Eq. 1-16):
      1. Concatenate Z_{1:L+S} with X padded by trailing zeros to X'_{1:L+S}.
      2. Apply legacy channel attention (W_q/k/v of size (L_tot, head_dim)).
      3. Patch reprogramming into compressed LLM vocabulary embedding space.
      4. Concatenate static prompt-as-prefix H_W and H_T per channel and run
         through LLM backbone; map output via continuous linear head.

    Explicit notes on details omitted by the main paper:
      - Output tensor reduction defaults to mean over token positions of the
        power channel followed by Linear(D, S) ('power_channel_mean').
      - Compressed vocabulary size V' is configured explicitly.
    """

    def __init__(self, n_cov: int, hist_steps: int, gap_steps: int,
                 target_steps: int, d_m: int, n_heads: int,
                 patch_len: int, stride: int, patch_plus_two: bool,
                 n_vocab: int, static_text: str, target_space: str,
                 reduction: str, u_max: float, clip_zero: bool,
                 train_p_mean: float, train_p_std: float,
                 backbone: 'HFLLMBackbone | NonLLMTransformerBackbone') -> None:
        """
        Build paper reproduction model components.

        Args:
            n_cov (int): Number of meteorological covariate channels C.
            hist_steps (int): Historical length L.
            gap_steps (int): Gap G between history and target windows.
            target_steps (int): Target length S.
            d_m (int): Reprogramming width d_m.
            n_heads (int): Reprogramming attention heads n_H.
            patch_len (int): Patch window P.
            stride (int): Patch stride L_S.
            patch_plus_two (bool): Use paper's L_P formula with +2.
            n_vocab (int): Compressed vocabulary size V'.
            static_text (str): Static prompt text used for all samples.
            target_space (str): Internal target space 'zscore' or 'unit'.
            reduction (str): Output reduction mode from LLM hidden states.
            u_max (float): Maximum capacity-unit prediction bound.
            clip_zero (bool): Whether to clip negative unit outputs to 0.
            train_p_mean (float): Training power mean for z-score inversion.
            train_p_std (float): Training power std for z-score inversion.
            backbone (HFLLMBackbone | NonLLMTransformerBackbone): Backbone.
        """
        super().__init__()
        self._c_seq = int(n_cov) + 1
        self._l_tot = int(hist_steps + gap_steps + target_steps)
        self._s = int(target_steps)
        self._target_space = str(target_space)
        self._reduction = str(reduction)
        self._u_max = float(u_max)
        self._clip_zero = bool(clip_zero)
        self._p_mean = float(train_p_mean)
        self._p_std = float(train_p_std)
        self._static_text = str(static_text)
        self._backbone = backbone

        self._legacy_cov = LegacyChannelAttention(
            n_cov, hist_steps, gap_steps, target_steps, d_m, n_heads, 1.0
        )
        d_llm = backbone.hidden_size()
        vocab_size = int(backbone.get_word_embeddings().shape[0])
        self._reprogram = PatchReprogrammer(
            patch_len=patch_len, stride=stride,
            patch_plus_two=patch_plus_two, d_m=d_m, n_heads=n_heads,
            out_dim=d_llm, vocab_size=vocab_size, n_vocab=n_vocab,
        )
        self._prompt_adapter = nn.Linear(d_llm, d_llm)
        if self._reduction == 'power_channel_mean':
            self._head = nn.Linear(d_llm, self._s)
        elif self._reduction == 'all_channels_mean':
            self._head = nn.Linear(self._c_seq * d_llm, self._s)
        else:
            raise ValueError(f'Unknown paper_output_reduction: {reduction}')

    def forward(self, batch: ForecastBatch) -> ForecastOutput:
        """
        Run full paper pipeline on one batch.

        Args:
            batch (ForecastBatch): Input batch; hist_power must be in the
                model's configured target_space scale.

        Returns:
            ForecastOutput: Capacity-unit and MW predictions.
        """
        b_sz = batch.hist_cov.shape[0]
        device = batch.hist_cov.device
        x_in = assemble_concat_input(
            batch.hist_power, batch.hist_cov, batch.fut_cov, self._l_tot
        )
        i_tilde, _ = self._legacy_cov.mix_full(x_in)
        h_t = self._reprogram(
            i_tilde.transpose(1, 2), self._backbone.get_word_embeddings()
        )  # (B, C_seq, L_P, D)
        t_emb = self._backbone.encode_texts(
            [self._static_text] * b_sz, device
        )
        h_w = self._prompt_adapter(t_emb).unsqueeze(1).expand(
            b_sz, self._c_seq, -1, -1
        )
        h_cat = torch.cat([h_w, h_t], dim=2)
        l_seq = h_cat.shape[2]
        h_flat = h_cat.reshape(b_sz * self._c_seq, l_seq, -1)
        out = self._backbone(h_flat).view(b_sz, self._c_seq, l_seq, -1)
        if self._reduction == 'power_channel_mean':
            pooled = out[:, -1, :, :].mean(dim=1)
            raw = self._head(pooled)
        else:
            pooled = out.mean(dim=2).reshape(b_sz, -1)
            raw = self._head(pooled)

        cap_col = batch.capacity_mw.unsqueeze(1)
        if self._target_space == 'zscore':
            pred_mw_raw = raw * self._p_std + self._p_mean
            pred_unit = pred_mw_raw / cap_col
        else:
            pred_unit = raw
        lower = 0.0 if self._clip_zero else -0.5
        pred_unit = pred_unit.clamp(min=lower, max=self._u_max)
        pred_mw = pred_unit * cap_col
        return ForecastOutput(
            pred_unit=pred_unit, pred_mw=pred_mw,
            gate=torch.ones_like(pred_unit), aux={},
        )

    def metadata(self) -> dict:
        """Return model provenance metadata for result tables."""
        is_llm = bool(self._backbone.is_real_llm())
        tag = self._backbone.tag()
        return {
            'model_class': type(self).__name__,
            'backbone_tag': tag,
            'control_label': (
                'LLM' if is_llm and 'random_init' not in tag
                else ('RANDOM_INIT_LLM' if is_llm else 'NON_LLM_CONTROL')
            ),
            'is_pretrained_llm': bool(is_llm and 'random_init' not in tag),
            'model_role': 'paper_reproduction',
            'target_space': self._target_space,
        }


class ModularScenarioModel(BaseForecaster):
    """
    Pluggable model for proposed method and all orthogonal ablations.

    Combines a CovariateFusionModule producing target context, a physical
    prior baseline u_base in capacity-unit space, an LLM backbone with a
    PromptModule (or a numeric scenario projection for non-LLM control
    backbones), a continuous residual/unit regression head, and a gated
    fusion between prior baseline and neural prediction.

    fusion_mode:
      - 'residual': pred_unit = u_base + gate * delta_u
      - 'convex':   pred_unit = gate * model_unit + (1 - gate) * u_base
    """

    def __init__(self, cov_module: CovariateFusionModule,
                 prompt_module: 'PromptModule | None',
                 profiler: ScenarioProfiler,
                 backbone: 'HFLLMBackbone | NonLLMTransformerBackbone',
                 target_steps: int, ctx_tokens: int, gate_bias_init: float,
                 gate_hidden: int, use_gate: bool, fusion_mode: str,
                 u_max: float, clip_zero: bool) -> None:
        """
        Build modular scenario model from injected OOP components.

        Args:
            cov_module (CovariateFusionModule): Covariate interaction module.
            prompt_module (PromptModule | None): Prompt builder for HF LLM;
                must be None when backbone is non-LLM.
            profiler (ScenarioProfiler): Scenario diagnostic builder.
            backbone: HFLLMBackbone or NonLLMTransformerBackbone instance.
            target_steps (int): Number of target forecast steps S.
            ctx_tokens (int): Number of context tokens fed to backbone.
            gate_bias_init (float): Initial gate logit bias (negative keeps
                initial gate near zero to protect physics baseline).
            gate_hidden (int): Hidden width of gate MLP.
            use_gate (bool): If False, gate fixed to 1 for ablation.
            fusion_mode (str): 'residual' or 'convex'.
            u_max (float): Upper physical capacity-unit bound.
            clip_zero (bool): Lower-bound zero clipping flag.
        """
        super().__init__()
        self._cov_module = cov_module
        self._prompt_module = prompt_module
        self._profiler = profiler
        self._backbone = backbone
        self._target_steps = int(target_steps)
        self._ctx_tokens = int(ctx_tokens)
        self._use_gate = bool(use_gate)
        self._fusion_mode = str(fusion_mode)
        self._u_max = float(u_max)
        self._clip_zero = bool(clip_zero)

        d_back = backbone.hidden_size()
        self._ctx_proj = nn.Linear(cov_module.d_out, self._ctx_tokens * d_back)
        self._diag_proj = nn.Linear(5, 2 * d_back)
        self._head = nn.Linear(d_back, self._target_steps)
        self._gate_net = nn.Sequential(
            nn.Linear(d_back + 5, gate_hidden), nn.ReLU(),
            nn.Linear(gate_hidden, 1),
        )
        last_layer = self._gate_net[-1]
        if isinstance(last_layer, nn.Linear):
            nn.init.constant_(last_layer.bias, float(gate_bias_init))

    def forward(self, batch: ForecastBatch) -> ForecastOutput:
        """
        Compute gated prior-plus-residual prediction on a batch.

        Args:
            batch (ForecastBatch): Batch with unit-space hist_power and
                target_unit (ModularScenarioModel operates in unit space).

        Returns:
            ForecastOutput: Unit and MW predictions plus gate and diagnostics.
        """
        b_sz = batch.hist_cov.shape[0]
        device = batch.hist_cov.device
        d_back = self._backbone.hidden_size()
        fut_ctx, info = self._cov_module(
            batch.hist_power, batch.hist_cov, batch.fut_cov, batch.prior_unit
        )
        ctx_tok = self._ctx_proj(fut_ctx).view(
            b_sz, self._ctx_tokens, d_back
        )
        diag_feat = self._profiler.features(
            batch.fut_irr_wm2, batch.prior_unit
        )
        if self._backbone.is_real_llm():
            if self._prompt_module is None:
                raise RuntimeError('PromptModule is required for HF backbone.')
            prefix = self._prompt_module(
                batch.fut_irr_wm2, batch.prior_unit, self._backbone
            )
            h_in = torch.cat([prefix, ctx_tok], dim=1)
        else:
            diag_tok = self._diag_proj(diag_feat).view(b_sz, 2, d_back)
            h_in = torch.cat([diag_tok, ctx_tok], dim=1)
        h_out = self._backbone(h_in)
        ctx_out = h_out[:, -self._ctx_tokens:, :]
        pooled = ctx_out.mean(dim=1)
        net_val = self._head(pooled)

        if self._use_gate:
            gate_logits = self._gate_net(torch.cat([pooled, diag_feat], dim=-1))
            gate_s = torch.sigmoid(gate_logits).to(device)
        else:
            gate_s = torch.ones(b_sz, 1, device=device)
        gate_full = gate_s.expand(-1, self._target_steps)

        if self._fusion_mode == 'residual':
            pred_u = batch.prior_unit + gate_full * net_val
        else:
            pred_u = gate_full * net_val + (1.0 - gate_full) * batch.prior_unit
        lower = 0.0 if self._clip_zero else -0.5
        pred_u = pred_u.clamp(min=lower, max=self._u_max)
        cap_col = batch.capacity_mw.unsqueeze(1)
        return ForecastOutput(
            pred_unit=pred_u, pred_mw=pred_u * cap_col,
            gate=gate_full, aux=info,
        )

    def metadata(self) -> dict:
        """Return model provenance and control-role metadata."""
        is_llm = bool(self._backbone.is_real_llm())
        tag = self._backbone.tag()
        label = (
            'RANDOM_INIT_LLM' if is_llm and 'random_init' in tag
            else ('LLM' if is_llm else 'NON_LLM_CONTROL')
        )
        return {
            'model_class': type(self).__name__,
            'cov_fusion_class': type(self._cov_module).__name__,
            'backbone_tag': tag,
            'control_label': label,
            'is_pretrained_llm': bool(is_llm and 'random_init' not in tag),
            'fusion_mode': self._fusion_mode,
            'use_gate': self._use_gate,
        }
