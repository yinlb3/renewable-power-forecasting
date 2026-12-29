# -*- coding: utf-8 -*-
# Founded: 2026-12-30
# Modified: 2026-12-30
# @author yinlb
"""Parameter-budget matching utilities for NoLLM ablation controls."""

import torch.nn as nn


class TransformerParamMatcher:
    """Build a Transformer encoder stack near a target parameter count."""

    def __init__(self, d_model: int, nhead: int, max_layers: int = 2,
                 dropout: float = 0.0) -> None:
        self._d = int(d_model)
        self._nhead = int(nhead)
        self._max_layers = max(int(max_layers), 1)
        self._dropout = float(dropout)

    @staticmethod
    def _layer_params(d_model: int, nhead: int, ffn: int) -> int:
        """Count parameters of one standard TransformerEncoderLayer."""
        layer = nn.TransformerEncoderLayer(
            d_model=int(d_model), nhead=int(nhead),
            dim_feedforward=int(ffn), dropout=0.0, batch_first=True,
        )
        return int(sum(p.numel() for p in layer.parameters()))

    def _best_ffn(self, layers: int, target: int) -> tuple[int, int]:
        """Binary-search feed-forward width closest to target/layers."""
        hi = max(4096, self._d * 64)
        lo = 1
        while lo < hi:
            mid = (lo + hi) // 2
            tot = layers * self._layer_params(self._d, self._nhead, mid)
            if tot < target:
                lo = mid + 1
            else:
                hi = mid
        best_f, best_diff, best_tot = 1, 10 ** 18, 0
        for ffn in {max(1, lo - 1), lo}:
            tot = layers * self._layer_params(self._d, self._nhead, ffn)
            diff = abs(tot - target)
            if diff < best_diff:
                best_f, best_diff, best_tot = ffn, diff, tot
        return best_f, best_tot

    def build(self, target_extra_params: int):
        """Return (encoder, info) closest to target_extra_params."""
        best = None
        for layers in range(1, self._max_layers + 1):
            ffn, tot = self._best_ffn(layers, int(target_extra_params))
            diff = abs(tot - int(target_extra_params))
            if best is None or diff < best[0]:
                best = (diff, layers, ffn)
        diff, layers, ffn = best
        layer = nn.TransformerEncoderLayer(
            d_model=self._d, nhead=self._nhead, dim_feedforward=ffn,
            dropout=self._dropout, batch_first=True,
        )
        enc = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False)
        achieved = int(sum(p.numel() for p in enc.parameters()))
        info = {
            'layers': int(layers), 'dim_feedforward': int(ffn),
            'target_extra': int(target_extra_params),
            'achieved_extra': achieved,
            'diff': abs(achieved - int(target_extra_params)),
        }
        return enc, info

    def copy(self) -> 'TransformerParamMatcher':
        """Return an independent matcher with the same architecture bounds."""
        return TransformerParamMatcher(
            self._d, self._nhead, self._max_layers, self._dropout)
