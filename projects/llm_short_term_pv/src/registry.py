# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Deep model registry (no non-deep-learning models allowed)."""

from .baselines_nn import CrossVarBaseline, PatchTSTBaseline, TimeReprogBaseline
from .config import apply_overrides
from .models import NwpLlmForecaster

DEEP_MODEL_KEYS = ('ours', 'ours_nwp', 'ours_hist', 'patchtst',
                   'cross_var', 'time_llm', 'no_llm')
NON_DL_TOKENS = (
    'lgbm',
    'lightgbm',
    'linear_sw',
    'ols',
    'anen',
    'physical_chain',
)


def build_model_by_key(key: str, cfg: dict, x_dim: int, site_dim: int,
                       horizon_len: int, prompt_hashes: list[str],
                       run_seed: int | None = None):
    """Build one registered deep model with explicit feature dimensions."""
    if key in ('ours', 'ours_nwp', 'ours_hist'):
        c2 = cfg if key == 'ours' else apply_overrides(cfg, {
            'data': {'include_history_power': key == 'ours_hist'},
        })
        return NwpLlmForecaster(
            c2,
            x_dim,
            site_dim,
            horizon_len,
            prompt_hashes,
            run_seed=run_seed,
        )
    if key == 'no_llm':
        c2 = apply_overrides(cfg, {'model': {'llm_mode': 'none'}})
        return NwpLlmForecaster(c2, x_dim, site_dim, horizon_len,
                                prompt_hashes, run_seed=run_seed)
    if key == 'patchtst':
        return PatchTSTBaseline(cfg, x_dim, horizon_len, site_dim=site_dim)
    if key == 'cross_var':
        return CrossVarBaseline(cfg, x_dim, horizon_len, site_dim=site_dim)
    if key == 'time_llm':
        return TimeReprogBaseline(cfg, x_dim, horizon_len, site_dim=site_dim)
    raise KeyError(f'Unknown deep model key (non-DL models excluded): {key}')
