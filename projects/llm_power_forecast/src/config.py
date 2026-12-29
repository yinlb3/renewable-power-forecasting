# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""YAML configuration loading, strict overrides and schema validation."""

import copy
import json
from pathlib import Path

import yaml

_REQUIRED_SECTIONS = (
    'paths', 'data', 'timing', 'protocol', 'split', 'features', 'target',
    'prior', 'cov_fusion', 'prompt', 'model', 'training', 'metrics',
    'experiments', 'extract',
)

_REQUIRED_REGIMES = (
    'overcast_low_irradiance', 'fluctuating_cloud_ramp',
    'stable_high_irradiance', 'moderate_mixed_irradiance',
)


def deep_merge(base: dict, override: dict) -> dict:
    """
    Recursively merge dictionaries without mutating inputs.

    Lists are replaced rather than merged element-wise.

    Args:
        base (dict): Base mapping.
        override (dict): Mapping whose values override base.

    Returns:
        dict: New merged dictionary.
    """
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _check_known_override_paths(base: dict, override: dict,
                                prefix: str) -> None:
    """Raise KeyError if an override introduces an undefined config path."""
    for key, val in override.items():
        full = f'{prefix}.{key}' if prefix else str(key)
        if key not in base:
            raise KeyError(f'Unknown override config key path: {full}')
        if isinstance(val, dict) and isinstance(base[key], dict):
            _check_known_override_paths(base[key], val, full)


def _check_no_placeholders(node: object, path: str) -> None:
    """Reject unresolved <PLACEHOLDER> strings in configuration."""
    if isinstance(node, str) and node.startswith('<') and node.endswith('>'):
        raise ValueError(f'Unresolved placeholder at {path}: {node}')
    if isinstance(node, dict):
        for key, val in node.items():
            _check_no_placeholders(val, f'{path}.{key}' if path else str(key))
    elif isinstance(node, list):
        for idx, val in enumerate(node):
            _check_no_placeholders(val, f'{path}[{idx}]')


def validate_config(cfg: dict) -> None:
    """
    Validate required sections and cross-field consistency.

    Args:
        cfg (dict): Configuration dictionary.

    Raises:
        KeyError: If any required top-level or nested key is missing.
        ValueError: If ratios, shapes or enumerations are inconsistent.
    """
    for sec in _REQUIRED_SECTIONS:
        if sec not in cfg:
            raise KeyError(f'Missing required config section: {sec}')
    _check_no_placeholders(cfg, 'config')

    proto = cfg['protocol']
    ratio_sum = proto['train_ratio'] + proto['val_ratio'] + proto['test_ratio']
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f'Split ratios must sum to 1.0, got {ratio_sum}')
    if proto['hist_steps'] < 4 or proto['target_steps'] < 1:
        raise ValueError('hist_steps and target_steps must be positive.')
    if proto['gap_steps'] < 0 or proto['embargo_steps'] < 0:
        raise ValueError('gap_steps and embargo_steps must be non-negative.')
    if proto['split_order'] not in ('chronological', 'random'):
        raise ValueError(f"Unknown split_order: {proto['split_order']}")

    if cfg['target']['space'] not in ('unit', 'zscore'):
        raise ValueError(f"Unknown target.space: {cfg['target']['space']}")
    if cfg['features']['scaling_mode'] not in (
        'physical_unit', 'source_zscore', 'global_zscore_unsafe'
    ):
        raise ValueError('Invalid features.scaling_mode.')

    m_cfg = cfg['model']
    if m_cfg['backbone_kind'] not in ('hf', 'non_llm'):
        raise ValueError('Invalid model.backbone_kind.')
    if m_cfg['fusion_mode'] not in ('residual', 'convex'):
        raise ValueError(f"Invalid model.fusion_mode: {m_cfg['fusion_mode']}")
    if cfg['prior']['kind'] not in (
        'daily_envelope', 'solar_geometry', 'mean_profile'
    ):
        raise ValueError(f"Invalid prior.kind: {cfg['prior']['kind']}")
    if cfg['cov_fusion']['kind'] not in ('talca', 'legacy_channel', 'identity'):
        raise ValueError('Invalid cov_fusion.kind.')
    if cfg['prompt']['kind'] not in ('adaptive', 'static'):
        raise ValueError(f"Invalid prompt.kind: {cfg['prompt']['kind']}")
    s_cfg = cfg['split']
    if s_cfg['mode'] not in ('per_station', 'global_calendar'):
        raise ValueError(f"Invalid split.mode: {s_cfg['mode']}")
    if not (0.0 < s_cfg['pos1'] < s_cfg['pos2'] < 1.0):
        raise ValueError('split requires 0 < pos1 < pos2 < 1.')
    if s_cfg['embargo_steps'] < 0 or s_cfg['horizon_steps'] < 1:
        raise ValueError('split embargo_steps >= 0 and horizon_steps >= 1.')
    if s_cfg['horizon_type'] not in ('day_ahead', 'multi_day'):
        raise ValueError(f"Invalid split.horizon_type: {s_cfg['horizon_type']}")
    st_txt = cfg['prompt']['static_text']
    if not isinstance(st_txt, str) or not st_txt:
        raise ValueError('prompt.static_text must be a non-empty string.')
    dyn = cfg['prompt']['dynamic_template']
    for token in ('{regime}', '{rad_level', '{var_ratio', '{ramp_ratio'):
        if token not in dyn:
            raise ValueError(f'dynamic_template missing {token}')
    phrases = cfg['prompt']['regime_phrases']
    for r_key in _REQUIRED_REGIMES:
        if r_key not in phrases or not isinstance(phrases[r_key], str):
            raise ValueError(f'regime_phrases missing key {r_key}')
    if m_cfg['llm_mode'] not in ('cache', 'hf_frozen', 'hf_lora'):
        raise ValueError(f"Invalid model.llm_mode: {m_cfg['llm_mode']}")
    if m_cfg['quant_bits'] not in (16, 8, 4):
        raise ValueError('model.quant_bits must be one of 16, 8, 4.')
    if m_cfg['lora_rank'] < 1:
        raise ValueError('model.lora_rank must be positive.')
    if not cfg['timing']['issue_hour_utc'] in range(0, 24):
        raise ValueError('timing.issue_hour_utc must be in [0, 23].')


def load_config(config_path: Path,
                local_override_path: Path | None = None) -> dict:
    """
    Load canonical YAML and optionally merge a local override file.

    Args:
        config_path (Path): Path to canonical config.yaml.
        local_override_path (Path | None): Optional override YAML path;
            when None, looks for config.local.yaml beside config_path.

    Returns:
        dict: Validated merged configuration dictionary.
    """
    cfg_path = Path(config_path).resolve()
    with cfg_path.open('r', encoding='utf-8') as fh:
        base = yaml.safe_load(fh)
    local_path = (
        Path(local_override_path)
        if local_override_path is not None
        else cfg_path.parent / 'config.local.yaml'
    )
    merged = base
    if local_path.is_file():
        with local_path.open('r', encoding='utf-8') as fh:
            loc = yaml.safe_load(fh) or {}
        _check_known_override_paths(base, loc, '')
        merged = deep_merge(base, loc)
    validate_config(merged)
    return merged


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """
    Apply strict experiment overrides (unknown keys raise KeyError).

    Args:
        cfg (dict): Base validated configuration.
        overrides (dict): Override subtree; keys must already exist in cfg.

    Returns:
        dict: New validated merged configuration.
    """
    _check_known_override_paths(cfg, overrides, '')
    merged = deep_merge(cfg, overrides)
    validate_config(merged)
    return merged


def save_json(path: Path, payload: dict) -> None:
    """
    Write a dictionary as UTF-8 JSON, creating parent directories.

    Args:
        path (Path): Destination file path.
        payload (dict): JSON-serializable dictionary.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
