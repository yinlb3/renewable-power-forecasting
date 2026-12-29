# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Experiment specifications: deep-only comparisons, ablations, A/B/C."""

from .config import apply_overrides
from .registry import DEEP_MODEL_KEYS, NON_DL_TOKENS

ABLATION_MAP = {
    'static_prompt': {'prompt': {'kind': 'static'}},
    'no_site': {'site': {'use_local_features': False}},
    'no_llm': {'model': {'llm_mode': 'none'}},
    'concat_fusion': {'site': {'inject_mode': 'concat'}},
    'enc_cross_var': {'model': {'num_encoder_type': 'cross_var_attn'}},
    'enc_gdn_ssm': {'model': {'num_encoder_type': 'gdn_ssm'}},
}


def _check_no_non_dl(names: list[str]) -> None:
    for n in names:
        if n not in DEEP_MODEL_KEYS:
            raise ValueError(f'Model {n
                } is not in deep-only registry {DEEP_MODEL_KEYS}')
        low = str(n).lower()
        if any(tok in low for tok in NON_DL_TOKENS):
            raise ValueError(f'Non-DL model token forbidden in comparisons: {
                    n}')


def _validate_overrides(cfg: dict, ov: dict) -> dict:
    return apply_overrides(cfg, ov)


def build_plan(cfg: dict) -> dict[int, dict]:
    """Build validated experiment plan for ids 1, 2, 3, 4."""
    exp_cfg = cfg['experiments']
    m1 = list(exp_cfg['exp1']['models'])
    _check_no_non_dl(m1)
    if 'ours' not in m1:
        raise ValueError(
            'exp1.models must include ours for paired attribution.')

    abs_list = list(exp_cfg['exp2']['ablations'])
    e2_entries = [{'key': 'ours', 'label': 'ours_full', 'overrides': {}}]
    for a in abs_list:
        if a not in ABLATION_MAP:
            raise ValueError(f'Unknown ablation name in config: {a}')
        ov = ABLATION_MAP[a]
        _validate_overrides(cfg, ov)
        e2_entries.append({'key': 'ours', 'label': f'ablation_{
                    a}', 'overrides': ov})
    e2_keys = [e['label'] for e in e2_entries]

    modes = list(exp_cfg['exp3']['modes'])
    e3_entries = []
    for m in modes:
        if m not in ('cache', 'hf_frozen', 'hf_lora'):
            raise ValueError(f'Invalid route mode in exp3: {m}')
        _validate_overrides(cfg, {'model': {'llm_mode': m}})
        e3_entries.append({'key': 'ours', 'label': f'route_{m
                }', 'overrides': {'model': {'llm_mode': m}}})

    plan = {
        1: {'title': 'Deep baseline main comparison', 'entries': [{
                    'key': m, 'label': m, 'overrides': {
                    }} for m in m1], 'stratify': True},
        2: {
            'title': 'Mechanism and LLM attribution ablations',
            'entries': e2_entries, 'stratify': False
        },
        3: {
            'title': 'Route A vs B vs C comparison',
            'entries': e3_entries, 'stratify': False
        },
        4: {
            'title': 'Lead-day and NWP-condition stratified evaluation',
            'entries': [
            ], 'reuse_exp': 1},
    }
    _ = e2_keys
    return plan
