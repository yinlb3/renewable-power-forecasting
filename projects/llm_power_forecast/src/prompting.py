# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Scenario diagnostics and static/adaptive prompt construction."""

import copy
import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from src.backbones import LLMBackbone


class ScenarioProfiler:
    """
    Leakage-safe weather scenario diagnostics from legal future covariates.

    Only future weather forecast irradiance and the physical prior baseline
    are used; future observed power is never accessed.

    Attributes:
        _thresholds: Threshold mapping for regime labels and text templates.
        _stc_ref: Reference irradiance in W/m2 for relative intensity scaling.
    """

    def __init__(self, thresholds: dict, stc_ref_wm2: float) -> None:
        """
        Initialize profiler thresholds and reference irradiance.

        Args:
            thresholds (dict): prompt.thresholds mapping with rad_high, rad_low,
                var_high and ramp_high explicit keys.
            stc_ref_wm2 (float): Reference irradiance (e.g. 1000 W/m2).
        """
        self._t = copy.deepcopy(thresholds)
        self._stc_ref = float(stc_ref_wm2)

    def _day_weights(self, fut_irr: torch.Tensor,
                     prior_unit: torch.Tensor) -> torch.Tensor:
        """Compute normalized daytime weights (B, S) summing to 1."""
        w = (prior_unit > 0.02).to(dtype=fut_irr.dtype)
        row_sum = w.sum(dim=1, keepdim=True)
        fallback = torch.ones_like(w)
        w_eff = torch.where(row_sum > 0, w, fallback)
        return w_eff / w_eff.sum(dim=1, keepdim=True).clamp_min(1e-6)

    def features(self, fut_irr_wm2: torch.Tensor,
                 prior_unit: torch.Tensor) -> torch.Tensor:
        """
        Compute 5 continuous scale-normalized scenario features.

        Args:
            fut_irr_wm2 (torch.Tensor): Raw future irradiance W/m2 (B, S).
            prior_unit (torch.Tensor): Prior baseline curve (B, S).

        Returns:
            torch.Tensor: Feature tensor (B, 5).
        """
        w = self._day_weights(fut_irr_wm2, prior_unit)
        mean_day = (w * fut_irr_wm2).sum(dim=1)
        peak = fut_irr_wm2.max(dim=1).values.clamp_min(10.0)
        dev_sq = (fut_irr_wm2 - mean_day.unsqueeze(1)) ** 2
        var_day = ((w * dev_sq).sum(dim=1)).sqrt() / peak
        diff = torch.abs(fut_irr_wm2[:, 1:] - fut_irr_wm2[:, :-1])
        w_diff = w[:, 1:] / w[:, 1:].sum(dim=1, keepdim=True).clamp_min(1e-6)
        ramp_day = (w_diff * diff).sum(dim=1) / peak
        s_len = fut_irr_wm2.shape[1]
        half = max(1, s_len // 2)
        w1 = w[:, :half] / w[:, :half].sum(dim=1, keepdim=True).clamp_min(1e-6)
        w2 = w[:, half:] / w[:, half:].sum(dim=1, keepdim=True).clamp_min(1e-6)
        first_half = (w1 * fut_irr_wm2[:, :half]).sum(dim=1)
        second_half = (w2 * fut_irr_wm2[:, half:]).sum(dim=1)
        trend = (second_half - first_half) / peak
        prior_mean = prior_unit.mean(dim=1)
        return torch.stack([
            prior_mean, mean_day / self._stc_ref, var_day, ramp_day, trend
        ], dim=-1)

    def regime_labels(self, fut_irr_wm2: torch.Tensor,
                      prior_unit: torch.Tensor) -> list[str]:
        """
        Assign discrete weather regime labels from scenario features.

        Args:
            fut_irr_wm2 (torch.Tensor): Raw irradiance (B, S).
            prior_unit (torch.Tensor): Prior curve (B, S).

        Returns:
            list[str]: One physical regime label per sample.
        """
        feats = self.features(fut_irr_wm2, prior_unit).detach().cpu().numpy()
        labels = []
        rad_low = float(self._t['rad_low'])
        rad_high = float(self._t['rad_high'])
        ramp_high = float(self._t['ramp_high'])
        var_high = float(self._t['var_high'])
        for row in feats:
            rad_level = float(row[1])
            var_ratio = float(row[2])
            ramp_ratio = float(row[3])
            if rad_level < rad_low:
                labels.append('overcast_low_irradiance')
            elif ramp_ratio > ramp_high or var_ratio > var_high:
                labels.append('fluctuating_cloud_ramp')
            elif rad_level >= rad_high:
                labels.append('stable_high_irradiance')
            else:
                labels.append('moderate_mixed_irradiance')
        return labels

    def build_texts(self, fut_irr_wm2: torch.Tensor,
                    prior_unit: torch.Tensor) -> list[str]:
        """
        Build per-sample English natural-language scenario templates.

        Templates describe high-level weather regime and constraints rather
        than dumping raw numeric sequences into strings.

        Args:
            fut_irr_wm2 (torch.Tensor): Raw future irradiance (B, S).
            prior_unit (torch.Tensor): Prior curve (B, S).

        Returns:
            list[str]: Prompt text per sample.
        """
        labels = self.regime_labels(fut_irr_wm2, prior_unit)
        feats = self.features(fut_irr_wm2, prior_unit).detach().cpu().tolist()
        texts = []
        for lbl, row in zip(labels, feats):
            txt = (
                f'Day-ahead PV scenario context: weather regime is {lbl}; '
                f'daytime irradiance index {row[1]:.2f}, cloud variability '
                f'{row[2]:.2f}, ramp intensity {row[3]:.2f}. Adjust clear-sky '
                f'baseline output with weather-consistent attenuation while '
                f'respecting capacity and diurnal boundaries.'
            )
            texts.append(txt)
        return texts

    def copy(self) -> 'ScenarioProfiler':
        """Return deep copy of ScenarioProfiler."""
        return copy.deepcopy(self)


class PromptModule(nn.Module, ABC):
    """
    Abstract prompt prefix builder returning (B, L_p, D) token embeddings.
    """

    @abstractmethod
    def forward(self, fut_irr_wm2: torch.Tensor, prior_unit: torch.Tensor,
                backbone: 'LLMBackbone') -> torch.Tensor:
        """
        Build dynamic or static prefix embeddings.

        Args:
            fut_irr_wm2 (torch.Tensor): Raw future irradiance (B, S).
            prior_unit (torch.Tensor): Prior baseline curve (B, S).
            backbone (LLMBackbone): Language model backbone instance.

        Returns:
            torch.Tensor: Prefix embeddings (B, L_p, D).
        """

    def copy(self) -> 'PromptModule':
        """Return deep copy of this prompt module."""
        return copy.deepcopy(self)


class StaticPromptModule(PromptModule):
    """
    Fixed static text prefix shared by all samples (main-paper style PaP).
    """

    def __init__(self, static_text: str, max_text_tokens: int,
                 d_llm: int) -> None:
        """
        Initialize static prompt settings and trainable adapter.

        Args:
            static_text (str): Fixed prompt sentence.
            max_text_tokens (int): Tokenizer max length metadata.
            d_llm (int): LLM hidden size D.
        """
        super().__init__()
        self._static_text = str(static_text)
        self._max_tok = int(max_text_tokens)
        self._adapter = nn.Linear(d_llm, d_llm)

    def forward(self, fut_irr_wm2: torch.Tensor, prior_unit: torch.Tensor,
                backbone: 'LLMBackbone') -> torch.Tensor:
        """
        Encode the fixed prompt once and repeat across batch items.

        Args:
            fut_irr_wm2 (torch.Tensor): Unused placeholder irradiance.
            prior_unit (torch.Tensor): Prior baseline curve (B, S); its batch
                dimension determines the output batch size.
            backbone (LLMBackbone): LLMBackbone with encode_texts method.

        Returns:
            torch.Tensor: Prefix embeddings (B, L_tok, D).
        """
        del fut_irr_wm2
        b_sz = prior_unit.shape[0]
        device = next(self.parameters()).device
        t_emb = backbone.encode_texts([self._static_text], device)
        adapted = self._adapter(t_emb)
        return adapted.expand(b_sz, -1, -1)


class AdaptiveScenarioPromptModule(PromptModule):
    """
    Sample-adaptive prompt combining scenario text templates and soft memory.

    Text templates carry high-level weather regime descriptions (not raw
    numeric strings) and soft prompt prototypes are retrieved via a learned
    router from continuous scenario diagnostics.
    """

    def __init__(self, profiler: ScenarioProfiler, d_llm: int,
                 use_text: bool, use_soft: bool, n_prototypes: int,
                 proto_tokens: int, router_key_dim: int) -> None:
        """
        Initialize adaptive prompt router and prototype bank.

        Args:
            profiler (ScenarioProfiler): Scenario feature/label builder.
            d_llm (int): LLM hidden size D.
            use_text (bool): Whether to include dynamic text template prefix.
            use_soft (bool): Whether to include retrieved soft prototypes.
            n_prototypes (int): Number K of scenario prompt prototypes.
            proto_tokens (int): Number of soft tokens per prototype.
            router_key_dim (int): Dimension of router query and prototype keys.
        """
        super().__init__()
        self._profiler = profiler
        self._use_text = bool(use_text)
        self._use_soft = bool(use_soft)
        self._d_llm = int(d_llm)
        self._k_proto = int(n_prototypes)
        self._proto_tok = int(proto_tokens)
        self._key_dim = int(router_key_dim)
        self._text_adapter = nn.Linear(d_llm, d_llm)
        self._soft_memory = nn.Parameter(
            torch.randn(self._k_proto, self._proto_tok, self._d_llm) * 0.02
        )
        self._key_bank = nn.Parameter(
            torch.randn(self._k_proto, self._key_dim) * 0.1
        )
        self._query_proj = nn.Sequential(
            nn.Linear(5, self._key_dim), nn.GELU(),
            nn.Linear(self._key_dim, self._key_dim),
        )
        self._fallback = nn.Parameter(torch.zeros(1, 1, d_llm))

    def forward(self, fut_irr_wm2: torch.Tensor, prior_unit: torch.Tensor,
                backbone: 'LLMBackbone') -> torch.Tensor:
        """
        Construct sample-specific prompt prefix (B, L_prefix, D).

        Args:
            fut_irr_wm2 (torch.Tensor): Raw future irradiance (B, S).
            prior_unit (torch.Tensor): Prior curve (B, S).
            backbone (LLMBackbone): LLMBackbone providing encode_texts.

        Returns:
            torch.Tensor: Prefix embeddings (B, L_prefix, D).
        """
        parts = []
        b_sz = fut_irr_wm2.shape[0]
        device = fut_irr_wm2.device
        if self._use_text:
            texts = self._profiler.build_texts(fut_irr_wm2, prior_unit)
            t_emb = backbone.encode_texts(texts, device)
            parts.append(self._text_adapter(t_emb))
        if self._use_soft:
            diag = self._profiler.features(fut_irr_wm2, prior_unit)
            query = self._query_proj(diag)
            logits = torch.matmul(query, self._key_bank.transpose(0, 1))
            logits = logits / math.sqrt(self._key_dim)
            weights = torch.softmax(logits, dim=-1)
            soft_seq = torch.einsum('bk,ktd->btd', weights, self._soft_memory)
            parts.append(soft_seq)
        if not parts:
            return self._fallback.expand(b_sz, -1, -1).to(device)
        return torch.cat(parts, dim=1)
