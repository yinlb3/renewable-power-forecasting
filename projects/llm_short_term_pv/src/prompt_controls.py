# -*- coding: utf-8 -*-
# Founded: 2026-12-30
# Modified: 2026-12-30
# @author yinlb
"""Prompt perturbation controls for LLM-contribution ablation studies."""

import copy

import numpy as np


class PromptControl:
    """Apply configured prompt control (none or deterministic shuffle)."""

    def __init__(self, cfg: dict) -> None:
        self._mode = str(cfg['prompt']['control'])

    @property
    def mode(self) -> str:
        """Configured prompt control mode."""
        return self._mode

    def apply(self, datasets: dict, seed: int) -> None:
        """Perturb prompt assignments in-place on dataset copies."""
        if self._mode == 'none':
            return
        if self._mode != 'shuffled':
            raise ValueError(f'Unknown prompt.control: {self._mode}')
        for ds in datasets.values():
            self._shuffle_dataset(ds, int(seed))

    @staticmethod
    def _shuffle_dataset(ds, seed: int) -> None:
        """Permute prompts and hashes across samples deterministically."""
        n = len(ds)
        if n < 2:
            return
        rng = np.random.default_rng(int(seed) + 10007)
        order = rng.permutation(n)
        if np.array_equal(order, np.arange(n)):
            order = np.roll(order, 1)
        ds.permute_prompts(order)

    def copy(self) -> 'PromptControl':
        """Return an independent copy with the same mode."""
        return PromptControl({'prompt': {'control': self._mode}})
