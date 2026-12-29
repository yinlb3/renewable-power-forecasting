# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Pure PyTorch LoRA layers with zero-initialized B (no peft dependency)."""

import copy
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wrap a frozen nn.Linear and add a trainable low-rank residual."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self._base = base
        for p in self._base.parameters():
            p.requires_grad_(False)
        self._r = int(rank)
        self._scale = float(alpha) / float(self._r)
        self._a = nn.Linear(base.in_features, self._r, bias=False)
        self._b = nn.Linear(self._r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self._a.weight, a=math.sqrt(5))
        nn.init.zeros_(self._b.weight)
        self._drop = nn.Dropout(float(dropout)
        ) if float(dropout) > 0 else nn.Identity()

    @property
    def weight(self) -> torch.Tensor:
        """Effective weight W + scale * B @ A for functional callers.

        Some PyTorch blocks (e.g. functional F.linear paths in MHA/FFN)
        read .weight directly instead of calling the module; exposing the
        merged weight ensures LoRA is never silently bypassed.
        """
        return self._base.weight + (
            self._b.weight @ self._a.weight) * self._scale

    @property
    def bias(self):
        """Frozen base bias (or None)."""
        return self._base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute frozen linear output plus scaled low-rank update."""
        base_out = self._base(x)
        delta = self._b(self._a(self._drop(x))) * self._scale
        return base_out + delta

    def copy(self):
        return copy.deepcopy(self)


def inject_lora(root: nn.Module, target_substrings: list[str], rank: int,
                alpha: float, dropout: float = 0.0) -> list[str]:
    """Replace matching nn.Linear children in root with LoRALinear wrappers.

    Returns sorted list of replaced module paths; raises if none matched.
    """
    replacements = []
    linear_names = []
    for name, mod in list(root.named_modules()):
        if isinstance(mod, nn.Linear):
            linear_names.append(name)
            if any(sub in name for sub in target_substrings):
                replacements.append(name)
    for full_name in replacements:
        parts = full_name.split('.')
        parent = root
        for p in parts[:-1]:
            parent = getattr(parent, p)
        old = getattr(parent, parts[-1])
        setattr(parent, parts[-1], LoRALinear(old, rank, alpha, dropout))
    if not replacements:
        preview = ', '.join(linear_names[:25])
        raise ValueError(
            f'No Linear layers matched {target_substrings
            }; sample names: {preview}'
        )
    return sorted(replacements)
