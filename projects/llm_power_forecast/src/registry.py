# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Explicit factories and registries for OOP experiment components."""

from src.backbones import HFLLMBackbone, NonLLMTransformerBackbone
from src.baselines_nn import (
    BiLSTMCovBaseline,
    DLinearCovBaseline,
    ITransformerBaseline,
    PatchTSTBaseline,
)
from src.cov_fusion import (
    CovariateFusionModule,
    IdentityCovFusion,
    LegacyChannelAttention,
    TimeAlignedCovFusion,
)
from src.models import (
    BaseForecaster,
    ModularScenarioModel,
    PaperTimeLLMModel,
)
from src.priors import (
    DailyEnvelopePrior,
    MeanProfilePrior,
    PhysicalPrior,
    SolarGeometryPrior,
)
from src.prompting import (
    AdaptiveScenarioPromptModule,
    PromptModule,
    ScenarioProfiler,
    StaticPromptModule,
)

MODEL_KINDS = (
    'scenario_llm', 'paper_time_llm',
    'dlinear_cov', 'patchtst', 'itransformer', 'bilstm_cov',
)

BACKBONE_KINDS = ('hf', 'non_llm')


def build_prior(cfg_prior: dict, lat: float, lon: float,
                u_max: float) -> PhysicalPrior:
    """
    Construct a PhysicalPrior implementation from explicit config.

    Args:
        cfg_prior (dict): prior configuration section.
        lat (float): Latitude for solar geometry prior.
        lon (float): Longitude for solar geometry prior.
        u_max (float): Upper unit clip from target config.

    Returns:
        PhysicalPrior: Unfitted prior instance (caller must fit on train).
    """
    kind = cfg_prior['kind']
    if kind == 'daily_envelope':
        return DailyEnvelopePrior(
            cfg_prior['quantile'], cfg_prior['smooth_kernel'],
            cfg_prior['steps_per_day'], u_max,
        )
    if kind == 'mean_profile':
        return MeanProfilePrior(
            cfg_prior['smooth_kernel'], cfg_prior['steps_per_day'], u_max,
        )
    if kind == 'solar_geometry':
        return SolarGeometryPrior(
            lat, lon, cfg_prior['clear_transmittance'], u_max,
        )
    raise ValueError(f'Unknown prior.kind: {kind}')


def build_backbone(cfg_model: dict):
    """
    Construct backbone wrapper (HF LLM or explicit non-LLM control).

    Args:
        cfg_model (dict): model configuration section.

    Returns:
        HFLLMBackbone | NonLLMTransformerBackbone: Backbone instance.
    """
    kind = cfg_model['backbone_kind']
    if kind == 'non_llm':
        return NonLLMTransformerBackbone(
            d_model=cfg_model['nonllm_d_model'],
            n_layers=cfg_model['nonllm_layers'],
            n_heads=cfg_model['nonllm_heads'],
            dropout=cfg_model['dropout'],
        )
    if kind == 'hf':
        return HFLLMBackbone(
            model_name_or_path=cfg_model['model_name_or_path'],
            freeze_mode=cfg_model['freeze_mode'],
            random_init=cfg_model['random_init'],
            local_files_only=cfg_model['local_files_only'],
            trust_remote_code=cfg_model['trust_remote_code'],
            num_layers_override=cfg_model['num_layers_override'],
            max_text_tokens=cfg_model['max_prompt_tokens_for_model'],
            partial_unfreeze_layers=cfg_model['partial_unfreeze_layers'],
        )
    raise ValueError(f'Unknown model.backbone_kind: {kind}')


def build_cov_module(cfg_cov: dict, n_cov: int, hist_steps: int,
                     gap_steps: int,
                     target_steps: int) -> CovariateFusionModule:
    """
    Construct covariate fusion module by kind.

    Args:
        cfg_cov (dict): cov_fusion section.
        n_cov (int): Covariate channel count C.
        hist_steps (int): History steps L.
        gap_steps (int): Gap steps G.
        target_steps (int): Target steps S.

    Returns:
        CovariateFusionModule: Module instance.
    """
    kind = cfg_cov['kind']
    d_model = int(cfg_cov['d_model'])
    if kind == 'talca':
        return TimeAlignedCovFusion(
            n_cov=n_cov, d_model=d_model, n_heads=cfg_cov['n_heads'],
            patch_len=cfg_cov['patch_len'],
            local_radius_steps=cfg_cov['local_radius_steps'],
            attn_scale_init=cfg_cov['attn_scale_init'],
            dropout=cfg_cov['dropout'],
        )
    if kind == 'legacy_channel':
        return LegacyChannelAttention(
            n_cov=n_cov, hist_steps=hist_steps, gap_steps=gap_steps,
            target_steps=target_steps, d_model=d_model,
            n_heads=cfg_cov['n_heads'],
            attn_scale_init=cfg_cov['attn_scale_init'],
        )
    if kind == 'identity':
        return IdentityCovFusion(n_cov=n_cov, d_model=d_model)
    raise ValueError(f'Unknown cov_fusion.kind: {kind}')


def build_scenario_profiler(cfg_prompt: dict) -> ScenarioProfiler:
    """
    Construct ScenarioProfiler from prompt configuration.

    Args:
        cfg_prompt (dict): prompt section of config.

    Returns:
        ScenarioProfiler: Profiler instance.
    """
    return ScenarioProfiler(cfg_prompt['thresholds'], cfg_prompt['stc_ref_wm2'])


def build_prompt_module(cfg_prompt: dict,
                        d_llm: int) -> PromptModule:
    """
    Construct static or adaptive prompt module.

    Args:
        cfg_prompt (dict): prompt section of config.
        d_llm (int): LLM hidden dimension D.

    Returns:
        PromptModule: Prompt module instance.
    """
    kind = cfg_prompt['kind']
    if kind == 'static':
        return StaticPromptModule(
            cfg_prompt['static_text'], cfg_prompt['max_text_tokens'], d_llm
        )
    if kind == 'adaptive':
        return AdaptiveScenarioPromptModule(
            profiler=build_scenario_profiler(cfg_prompt),
            d_llm=d_llm,
            use_text=cfg_prompt['use_text_template'],
            use_soft=cfg_prompt['use_soft_prototypes'],
            n_prototypes=cfg_prompt['n_prototypes'],
            proto_tokens=cfg_prompt['proto_tokens'],
            router_key_dim=cfg_prompt['router_key_dim'],
        )
    raise ValueError(f'Unknown prompt.kind: {kind}')


def _build_scenario_model(cfg: dict, n_cov: int) -> ModularScenarioModel:
    """Construct ModularScenarioModel with pluggable components."""
    m = cfg['model']
    p = cfg['protocol']
    backbone = build_backbone(m)
    cov_mod = build_cov_module(
        cfg['cov_fusion'], n_cov, p['hist_steps'], p['gap_steps'],
        p['target_steps'],
    )
    prompt_mod = (
        build_prompt_module(cfg['prompt'], backbone.hidden_size())
        if backbone.is_real_llm() else None
    )
    return ModularScenarioModel(
        cov_module=cov_mod, prompt_module=prompt_mod,
        profiler=build_scenario_profiler(cfg['prompt']),
        backbone=backbone, target_steps=p['target_steps'],
        ctx_tokens=m['ctx_tokens'], gate_bias_init=m['gate_bias_init'],
        gate_hidden=m['gate_hidden'], use_gate=m['use_gate'],
        fusion_mode=m['fusion_mode'], u_max=cfg['target']['u_max'],
        clip_zero=cfg['target']['clip_zero'],
    )


def _build_neural_baseline(cfg: dict, n_cov: int,
                           kind: str) -> BaseForecaster:
    """Construct non-LLM neural baselines with explicit shapes."""
    m = cfg['model']
    p = cfg['protocol']
    l_s = p['hist_steps']
    s_s = p['target_steps']
    t_l = l_s + p['gap_steps'] + s_s
    u_max = cfg['target']['u_max']
    if kind == 'dlinear_cov':
        return DLinearCovBaseline(
            hist_steps=l_s, target_steps=s_s, n_cov=n_cov,
            moving_avg_kernel=m['baseline_moving_avg'], u_max=u_max,
        )
    if kind == 'patchtst':
        return PatchTSTBaseline(
            total_len=t_l, target_steps=s_s, n_cov=n_cov,
            patch_len=m['baseline_patch_len'], stride=m['baseline_stride'],
            d_model=m['baseline_patch_d'], n_layers=m['nonllm_layers'],
            n_heads=m['nonllm_heads'], dropout=m['dropout'], u_max=u_max,
        )
    if kind == 'itransformer':
        return ITransformerBaseline(
            total_len=t_l, target_steps=s_s, n_cov=n_cov,
            d_model=m['baseline_patch_d'], n_layers=m['nonllm_layers'],
            n_heads=m['nonllm_heads'], dropout=m['dropout'], u_max=u_max,
        )
    if kind == 'bilstm_cov':
        return BiLSTMCovBaseline(
            hist_steps=l_s, target_steps=s_s, n_cov=n_cov,
            hidden_size=m['lstm_hidden'], n_layers=m['lstm_layers'],
            recursive=m['lstm_recursive'], u_max=u_max,
        )
    raise ValueError(f'Unknown baseline model kind: {kind}')


def build_model(cfg: dict, n_cov: int,
                train_p_mean: float = 0.0,
                train_p_std: float = 1.0) -> BaseForecaster:
    """
    Unified model factory dispatching by cfg['model']['kind'].

    Args:
        cfg (dict): Validated full configuration dictionary.
        n_cov (int): Number of covariate channels C in batch.
        train_p_mean (float): Train power mean (used by paper zscore model).
        train_p_std (float): Train power std (used by paper zscore model).

    Returns:
        BaseForecaster: Constructed model instance (not yet moved to device).
    """
    kind = cfg['model']['kind']
    if kind == 'paper_time_llm':
        m = cfg['model']
        p = cfg['protocol']
        backbone = build_backbone(m)
        return PaperTimeLLMModel(
            n_cov=n_cov, hist_steps=p['hist_steps'], gap_steps=p['gap_steps'],
            target_steps=p['target_steps'], d_m=m['paper_d_m'],
            n_heads=m['paper_n_heads'], patch_len=m['paper_patch_len'],
            stride=m['paper_stride'], patch_plus_two=m['paper_patch_plus_two'],
            n_vocab=m['paper_n_vocab'], static_text=m['paper_static_prompt'],
            target_space=m['paper_target_space'],
            reduction=m['paper_output_reduction'],
            u_max=cfg['target']['u_max'], clip_zero=cfg['target']['clip_zero'],
            train_p_mean=train_p_mean, train_p_std=train_p_std,
            backbone=backbone,
        )
    if kind == 'scenario_llm':
        return _build_scenario_model(cfg, n_cov)
    if kind in ('dlinear_cov', 'patchtst', 'itransformer', 'bilstm_cov'):
        return _build_neural_baseline(cfg, n_cov, kind)
    raise ValueError(f'Unknown model.kind: {kind} (supported: {MODEL_KINDS})')
