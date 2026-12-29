# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Deep model registry (no non-deep-learning models allowed)."""

from .baselines_nn import CrossVarBaseline, PatchTSTBaseline, TimeReprogBaseline
from .config import apply_overrides
from .models import NwpLlmForecaster

DEEP_MODEL_KEYS = ('ours', 'patchtst', 'cross_var', 'time_llm', 'no_llm')
NON_DL_TOKENS = (
    'lgbm',
    'lightgbm',
    'linear_sw',
    'ols',
    'anen',
    'physical_chain',
)


def build_model_by_key(key: str, cfg: dict, x_dim: int, site_dim: int,
                       horizon_len: int, prompt_hashes: list[str]):
    """Build one registered deep model with explicit feature dimensions."""
    if key == 'ours':
        return NwpLlmForecaster(
            cfg,
            x_dim,
            site_dim,
            horizon_len,
            prompt_hashes,
        )
    if key == 'no_llm':
        c2 = apply_overrides(cfg, {'model': {'llm_mode': 'none'}})
        return NwpLlmForecaster(c2, x_dim, site_dim, horizon_len, prompt_hashes)
    if key == 'patchtst':
        return PatchTSTBaseline(cfg, x_dim, horizon_len)
    if key == 'cross_var':
        return CrossVarBaseline(cfg, x_dim, horizon_len)
    if key == 'time_llm':
        return TimeReprogBaseline(cfg, x_dim, horizon_len)
    raise KeyError(f'Unknown deep model key (non-DL models excluded): {key}')
