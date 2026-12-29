# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Experiment specifications: deep-only comparisons, ablations, A/B/C."""

from .config import apply_overrides
from .registry import DEEP_MODEL_KEYS, NON_DL_TOKENS

ABLATION_MAP = {
    'static_prompt': {'prompt': {'kind': 'static'}},
    'no_site': {'site': {'use_local_features': False},
                'prompt': {'use_site_context': False}},
    'no_llm': {'model': {'llm_mode': 'none'}},
    'concat_fusion': {'site': {'inject_mode': 'concat'}},
    'shuffled_prompt': {'prompt': {'control': 'shuffled'}},
    'random_features_a': {'model': {'cache_random_init': True}},
    'random_backbone_b': {'model': {'llm_mode': 'hf_frozen',
                                   'random_init_backbone': True}},
    'random_backbone_c': {'model': {'llm_mode': 'hf_lora',
                                    'random_init_backbone': True}},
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
    ours_names = [m for m in m1 if m.startswith('ours')]
    if not ours_names:
        raise ValueError(
            'exp1.models must include ours_nwp/ours_hist for paired '
            'attribution.')
    e1_entries = []
    # ours_nwp: NWP-only inputs; ours_hist: NWP + pre-cutoff history power.
    for m in m1:
        if m.startswith('ours'):
            use_hist = (m == 'ours_hist')
            e1_entries.append({
                'key': 'ours', 'label': m,
                'overrides': {'data': {'include_history_power': use_hist}},
            })
        else:
            e1_entries.append({'key': m, 'label': m, 'overrides': {}})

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
    ctrl_names = list(exp_cfg['exp3'].get('random_controls', []))
    for cname in ctrl_names:
        if cname not in ABLATION_MAP:
            raise ValueError(
                f'Unknown exp3 random control: {cname}')
        ov = ABLATION_MAP[cname]
        model_ov = ov.get('model', {})
        is_random = bool(model_ov.get('random_init_backbone', False)
                         or model_ov.get('cache_random_init', False))
        if not is_random:
            raise ValueError(
                f'exp3 control must randomize the LLM branch: {cname}')
        _validate_overrides(cfg, ov)
        e3_entries.append(
            {'key': 'ours', 'label': cname, 'overrides': ov})

    plan = {
        1: {'title': 'Deep-Baseline Comparison',
            'entries': e1_entries, 'stratify': True},
        2: {
            'title': 'Ablation and LLM-Contribution Analysis',
            'entries': e2_entries, 'stratify': False
        },
        3: {
            'title': 'Route A/B/C Accuracy-Efficiency Trade-off',
            'entries': e3_entries, 'stratify': False
        },
        4: {
            'title': 'NWP-Condition Stratified Evaluation',
            'entries': [
            ], 'reuse_exp': 1},
    }
    _ = e2_keys
    return plan
