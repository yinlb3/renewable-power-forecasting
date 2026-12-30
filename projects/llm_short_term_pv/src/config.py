# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""YAML configuration loading, strict overrides and schema validation."""

import copy
import json
from pathlib import Path

import yaml

_REQUIRED = (
    'paths', 'data', 'protocol', 'split', 'strategy', 'features', 'target',
    'site', 'prompt', 'model', 'training', 'metrics', 'experiments', 'extract',
    'estimates',
)
_REGIMES = (
    'overcast_low_irradiance', 'fluctuating_cloud_ramp',
    'stable_high_irradiance', 'moderate_mixed_irradiance',
)


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base without mutating inputs."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _check_paths(base: dict, over: dict, prefix: str) -> None:
    """Reject override keys that do not exist in base configuration."""
    for k, v in over.items():
        full = f'{prefix}.{k}' if prefix else str(k)
        if k not in base:
            raise KeyError(f'Unknown override config path: {full}')
        if isinstance(v, dict) and isinstance(base[k], dict):
            _check_paths(base[k], v, full)


def _no_angle(node: object, path: str) -> None:
    """Reject unresolved <PLACEHOLDER> strings in config."""
    if isinstance(node, str) and node.startswith('<') and node.endswith('>'):
        raise ValueError(f'Unresolved placeholder at {path}: {node}')
    if isinstance(node, dict):
        for k, v in node.items():
            _no_angle(v, f'{path}.{k}' if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _no_angle(v, f'{path}[{i}]')


def validate_config(cfg: dict) -> None:
    """Validate required sections, ratios, modes and template keys."""
    for sec in _REQUIRED:
        if sec not in cfg:
            raise KeyError(f'Missing required config section: {sec}')
    _no_angle(cfg, 'config')

    d_cfg = cfg['data']
    n_nwp = len(d_cfg['nwp_columns'])
    if n_nwp < 1 or len(d_cfg['cov_scales']) != n_nwp:
        raise ValueError('data.cov_scales must match nwp_columns length.')
    if d_cfg['freq_minutes'] <= 0:
        raise ValueError('data.freq_minutes must be positive.')

    sp = cfg['split']
    if sp['mode'] not in ('per_station', 'global_calendar'):
        raise ValueError(f"Invalid split.mode: {sp['mode']}")
    if sp['mode'] == 'global_calendar' and str(cfg['strategy'][
            'full_horizon_nwp_source']) != 'pvod_window_stack':
        raise ValueError(
            'split.mode=global_calendar requires pvod_window_stack source.')
    if sp['mode'] == 'global_calendar' and bool(cfg['data'][
            'include_history_power']):
        raise ValueError(
            'global_calendar forbids include_history_power (station05 has '
            'no train days; history lags would cross the global cutoff).')
    if not (0.0 < sp['pos1'] < sp['pos2'] < 1.0):
        raise ValueError('split requires 0 < pos1 < pos2 < 1.')
    if sp['embargo_steps'] < 0 or sp['window_stride_days'] < 1:
        raise ValueError('split embargo_steps >= 0 and stride >= 1.')
    if int(sp['window_stride_days']) > int(sp['window_days']):
        raise ValueError('split.window_stride_days must be <= window_days.')
    if sp['window_days'] < 1:
        raise ValueError('split.window_days must be positive.')

    stg = cfg['strategy']
    if stg['train_mode'] not in ('joint_7d', 'shared_blocks', 'nearest_1d'):
        raise ValueError(f"Invalid strategy.train_mode: {stg['train_mode']}")
    exp_h = sp['window_days'] * 24
    if int(stg['infer_horizon_hours']) != exp_h:
        raise ValueError(
            'strategy.infer_horizon_hours must equal window_days*24.',
        )
    if stg['autoregressive_power_feedback'] is not False:
        raise ValueError('Recursive power feedback is forbidden.')
    if stg['lead_conditioning'] not in ('feature', 'none'):
        raise ValueError('strategy.lead_conditioning must be feature or none.')
    src = stg['full_horizon_nwp_source']
    if src not in ('pvod_window_stack', 'external_runs'):
        raise ValueError('Invalid strategy.full_horizon_nwp_source.')
    if src == 'external_runs' and not str(cfg['paths']['external_nwp_parquet']):
        raise ValueError(
            'paths.external_nwp_parquet required for external_runs.',
        )
    if int(stg['runs_per_day']) < 1 or int(stg['run_day_offset_days']) < 0:
        raise ValueError(
            'strategy runs_per_day >= 1 and run_day_offset_days >= 0.',
        )

    if cfg['target']['space'] not in ('unit', 'zscore'):
        raise ValueError('target.space must be unit or zscore.')
    if cfg['site']['inject_mode'] not in ('film', 'concat'):
        raise ValueError('site.inject_mode must be film or concat.')

    pr = cfg['prompt']
    if pr['kind'] not in ('adaptive', 'static', 'rich'):
        raise ValueError(f"Invalid prompt.kind: {pr['kind']}")
    if pr['control'] not in ('none', 'shuffled'):
        raise ValueError(f"Invalid prompt.control: {pr['control']}")
    if not isinstance(pr['static_text'], str) or not pr['static_text']:
        raise ValueError('prompt.static_text must be non-empty.')
    dyn = pr['dynamic_template']
    for tok in ('{regime}', '{rad_level', '{var_ratio', '{ramp_ratio'):
        if tok not in dyn:
            raise ValueError(f'dynamic_template missing placeholder {tok}')
    if pr['kind'] == 'rich':
        rt = str(pr.get('rich_template', ''))
        if not rt:
            raise ValueError('prompt.rich_template required for rich kind.')
        for tok in ('{rad_level', '{var_ratio', '{ramp_ratio',
                    '{regime_1}', '{regime_7}'):
            if tok not in rt:
                raise ValueError(f'rich_template missing placeholder {tok}')
    sit_t = pr['site_context_template']
    for tok in ('{lat', '{lon', '{cap_mw', '{tilt', '{dc_ac_ratio'):
        if tok not in sit_t:
            raise ValueError(f'site_context_template missing {tok}')
    for rk in _REGIMES:
        if rk not in pr['regime_phrases'] or not pr['regime_phrases'][rk]:
            raise ValueError(f'prompt.regime_phrases missing {rk}')

    m = cfg['model']
    if m['llm_mode'] not in ('cache', 'hf_frozen', 'hf_lora', 'none'):
        raise ValueError(f"Invalid model.llm_mode: {m['llm_mode']}")
    if str(m.get('cache_norm', 'none')) not in (
            'none', 'center', 'l2', 'center_l2', 'whiten'):
        raise ValueError('Invalid model.cache_norm.')
    if m['num_encoder_type'] not in ('patch_attn', 'cross_var_attn', 'gdn_ssm'):
        raise ValueError('Invalid model.num_encoder_type.')
    if m['quant_bits'] not in (16, 8, 4):
        raise ValueError('model.quant_bits must be 16, 8 or 4.')
    if m['lora_rank'] < 1 or m['soft_prompt_tokens'] < 0:
        raise ValueError('lora_rank >= 1 and soft_prompt_tokens >= 0.')
    if int(m['no_llm_layers']) < 1:
        raise ValueError('model.no_llm_layers must be >= 1.')
    if m['no_llm_ref_mode'] not in ('cache', 'hf_frozen', 'hf_lora'):
        raise ValueError('model.no_llm_ref_mode must name an LLM mode.')
    if m['context_patch_len'] < 1 or m['context_patch_stride'] < 1:
        raise ValueError('context_patch_len and stride must be >= 1.')

    tr = cfg['training']
    if tr['batch_size'] < 1 or tr['epochs'] < 1 or tr['patience'] < 1:
        raise ValueError('training batch_size, epochs and patience >= 1.')
    if len(tr['seeds']) < 1:
        raise ValueError('training.seeds must not be empty.')
    if float(tr['warmup_ratio']) < 0.0:
        raise ValueError('training.warmup_ratio must be >= 0.')

    art = cfg['experiments']['artifacts']
    if not isinstance(art['source_dirs'], list):
        raise ValueError('experiments.artifacts.source_dirs must be a list.')
    if str(cfg['strategy']['full_horizon_nwp_source']
          ) == 'external_runs' and bool(
              cfg['data'].get('include_history_power', False)):
        raise ValueError(
            'data.include_history_power is not implemented for '
            'external_runs; disable it or select pvod_window_stack.')
    if not isinstance(cfg['metrics']['dm_enabled'], bool):
        raise ValueError('metrics.dm_enabled must be boolean.')
    est = cfg['estimates']
    if est['enabled'] and not str(est['out_dir']):
        raise ValueError('estimates.out_dir required when enabled.')


def load_config(config_path: Path,
                local_path: Path | None = None) -> dict:
    """Load canonical YAML plus optional local override (deep merged)."""
    p = Path(config_path).resolve()
    with p.open('r', encoding='utf-8') as fh:
        base = yaml.safe_load(fh)
    loc = Path(local_path) if local_path else p.parent / 'config.local.yaml'
    cfg = base
    if loc.is_file():
        with loc.open('r', encoding='utf-8') as fh:
            over = yaml.safe_load(fh) or {}
        _check_paths(base, over, '')
        cfg = deep_merge(base, over)
    validate_config(cfg)
    return cfg


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Apply strict deep overrides and re-validate the merged result."""
    _check_paths(cfg, overrides, '')
    merged = deep_merge(cfg, overrides)
    validate_config(merged)
    return merged


def save_json(path: Path, payload: dict) -> None:
    """Write dictionary as UTF-8 JSON to a new or explicit target file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
