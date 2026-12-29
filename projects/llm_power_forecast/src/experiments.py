# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Experiment specifications, arm definitions and experiment registry."""

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.config import deep_merge


@dataclass
class ArmSpec:
    """
    One experimental arm (model configuration plus evaluation protocol mode).

    Attributes:
        arm_id: Short unique identifier within the experiment.
        model_kind: Model kind dispatched by registry.build_model.
        overrides: Strict config override subtree merged onto base config.
        eval_mode: 'in_domain', 'zero_shot' or 'few_shot'.
        tags: Human-readable provenance tags for summary tables.
        is_external_baseline: True when evaluated from data column without
            training a model (e.g. grid operator official forecast).
    """

    arm_id: str
    model_kind: str
    overrides: dict = field(default_factory=dict)
    eval_mode: str = 'in_domain'
    tags: list[str] = field(default_factory=list)
    is_external_baseline: bool = False

    def __post_init__(self) -> None:
        """Ensure model.kind override matches declared model_kind."""
        self.overrides = deep_merge(
            self.overrides, {'model': {'kind': self.model_kind}}
        )
        self.tags = list(self.tags)

    def copy(self) -> 'ArmSpec':
        """Return deep copy of this ArmSpec."""
        return copy.deepcopy(self)


class Experiment(ABC):
    """
    Abstract experiment specification holding an arm matrix and reference.

    Class attributes:
        EXP_ID: Canonical numeric string id ('1' to '6').
        ALIAS: Text alias such as 'exp1'.
        TITLE: Short English experiment title.
        DESCRIPTION: Scientific question addressed by this experiment.
        REFERENCE_ARM_ID: Reference arm id for paired comparisons.
    """

    EXP_ID: str = ''
    ALIAS: str = ''
    TITLE: str = ''
    DESCRIPTION: str = ''
    REFERENCE_ARM_ID: str = ''

    @abstractmethod
    def build_arms(self, cfg: dict) -> list[ArmSpec]:
        """
        Build the ordered list of experimental arms.

        Args:
            cfg (dict): Base validated configuration dictionary.

        Returns:
            list[ArmSpec]: Arms to execute under a common protocol.
        """
        raise NotImplementedError

    def describe(self) -> dict:
        """
        Return experiment description metadata (without cfg-dependent arms).

        Returns:
            dict: Metadata dictionary.
        """
        return {
            'exp_id': self.EXP_ID,
            'alias': self.ALIAS,
            'title': self.TITLE,
            'description': self.DESCRIPTION,
            'reference_arm_id': self.REFERENCE_ARM_ID,
        }

    def copy(self) -> 'Experiment':
        """Return a deep copy of this experiment specification."""
        return copy.deepcopy(self)


class Exp1MainBenchmark(Experiment):
    """Exp1: overall benchmark against field and method baselines."""

    EXP_ID = '1'
    ALIAS = 'exp1'
    TITLE = 'Overall day-ahead benchmark with official and neural baselines'
    DESCRIPTION = (
        'Compare proposed scenario-prior residual LLM against the reproduced '
        'main-paper model, grid-operator day-ahead forecast (Elia column, '
        'when present) and strong non-LLM method baselines.'
    )
    REFERENCE_ARM_ID = 'paper_time_llm_repro'

    def build_arms(self, cfg: dict) -> list[ArmSpec]:
        """Build benchmark arms from base configuration."""
        arms = []
        if cfg['experiments']['exp1']['include_official_baseline']:
            arms.append(ArmSpec(
                arm_id='external_elia_official', model_kind='dlinear_cov',
                eval_mode='in_domain', is_external_baseline=True,
                tags=['EXTERNAL_FIELD_BASELINE', 'NO_TRAINING'],
            ))
        arms.extend([
            ArmSpec(
                'baseline_dlinear_cov', 'dlinear_cov', tags=['NON_LLM_BASELINE']
            ),
            ArmSpec(
                'baseline_patchtst', 'patchtst', tags=['NON_LLM_BASELINE']
            ),
            ArmSpec(
                'baseline_itransformer', 'itransformer',
                tags=['NON_LLM_BASELINE'],
            ),
            ArmSpec(
                'paper_time_llm_repro', 'paper_time_llm',
                tags=['PAPER_REPRO_LLM'],
            ),
            ArmSpec(
                'proposed_scenario_llm', 'scenario_llm', tags=['PROPOSED_LLM']
            ),
        ])
        return arms


class Exp2AttributionAblation(Experiment):
    """Exp2: module and LLM causal attribution ablation matrix."""

    EXP_ID = '2'
    ALIAS = 'exp2'
    TITLE = 'Component and LLM causal attribution ablation'
    DESCRIPTION = (
        'Test whether gains come from TALCA interaction, adaptive scenario '
        'prompting, physical prior, gating or genuinely from pretrained LLM '
        'weights via w/o LLM and random-init LLM controls (Tan et al. / CiK).'
    )
    REFERENCE_ARM_ID = 'a0_full_proposed'

    def build_arms(self, cfg: dict) -> list[ArmSpec]:
        """Build ablation arms; cfg reserved for protocol-level overrides."""
        del cfg
        return [
            ArmSpec('a0_full_proposed', 'scenario_llm', tags=['PROPOSED_LLM']),
            ArmSpec(
                'a1_legacy_cov_instead_talca', 'scenario_llm',
                overrides={'cov_fusion': {'kind': 'legacy_channel'}},
                tags=['ABLATION_COV_MODULE'],
            ),
            ArmSpec(
                'a2_static_prompt_instead_adaptive', 'scenario_llm',
                overrides={'prompt': {'kind': 'static'}},
                tags=['ABLATION_PROMPT'],
            ),
            ArmSpec(
                'a3_mean_profile_prior_instead_envelope', 'scenario_llm',
                overrides={'prior': {'kind': 'mean_profile'}},
                tags=['ABLATION_PHYSICAL_PRIOR'],
            ),
            ArmSpec(
                'a4_ungated_residual_gate_one', 'scenario_llm',
                overrides={'model': {'use_gate': False}},
                tags=['ABLATION_GATE'],
            ),
            ArmSpec(
                'a5_no_llm_transformer_control', 'scenario_llm',
                overrides={'model': {'backbone_kind': 'non_llm'}},
                tags=['NON_LLM_CONTROL', 'ABLATION_NO_LLM'],
            ),
            ArmSpec(
                'a6_random_init_llm_no_pretrain', 'scenario_llm',
                overrides={'model': {'random_init': True}},
                tags=['RANDOM_INIT_LLM', 'ABLATION_NO_PRETRAINING'],
            ),
            ArmSpec(
                'a7_identity_cov_instead_talca', 'scenario_llm',
                overrides={'cov_fusion': {'kind': 'identity'}},
                tags=['ABLATION_COV_MODULE'],
            ),
            ArmSpec(
                'a8_convex_dual_path_fusion', 'scenario_llm',
                overrides={'model': {'fusion_mode': 'convex'}},
                tags=['FUSION_VARIANT'],
            ),
        ]


class Exp3ZeroFewShotTransfer(Experiment):
    """Exp3: cross-region zero-shot and few-shot transfer protocols."""

    EXP_ID = '3'
    ALIAS = 'exp3'
    TITLE = 'Cross-region zero-shot and few-shot transfer evaluation'
    DESCRIPTION = (
        'Train on source region and evaluate on unseen target region with '
        'strict source-only statistics, then with limited initial target '
        'fine-tuning; reports main-paper Eq.24 zero-shot error increase.'
    )
    REFERENCE_ARM_ID = 'transfer_proposed_zeroshot'

    def build_arms(self, cfg: dict) -> list[ArmSpec]:
        """Build cross-region arms with configured few-shot horizon."""
        fs_days = int(cfg['experiments']['exp3']['few_shot_days'])
        fs_override = {'protocol': {'few_shot_days': fs_days}}
        return [
            ArmSpec(
                'transfer_dlinear_zeroshot', 'dlinear_cov',
                eval_mode='zero_shot', tags=['NON_LLM_BASELINE'],
            ),
            ArmSpec(
                'transfer_patchtst_zeroshot', 'patchtst',
                eval_mode='zero_shot', tags=['NON_LLM_BASELINE'],
            ),
            ArmSpec(
                'transfer_paper_time_llm_zeroshot', 'paper_time_llm',
                eval_mode='zero_shot', tags=['PAPER_REPRO_LLM'],
            ),
            ArmSpec(
                'transfer_proposed_zeroshot', 'scenario_llm',
                eval_mode='zero_shot', tags=['PROPOSED_LLM'],
            ),
            ArmSpec(
                'transfer_paper_fewshot', 'paper_time_llm',
                overrides=deep_merge(fs_override, {
                    'training': {
                        'finetune_trainable_substrings': [
                            '_head', '_prompt_adapter'
                        ]
                    }
                }),
                eval_mode='few_shot', tags=['PAPER_REPRO_LLM', 'FEW_SHOT'],
            ),
            ArmSpec(
                'transfer_proposed_fewshot', 'scenario_llm',
                overrides=fs_override, eval_mode='few_shot',
                tags=['PROPOSED_LLM', 'FEW_SHOT'],
            ),
        ]


class Exp4RegimeMechanism(Experiment):
    """Exp4: weather-regime performance and mechanism interpretability."""

    EXP_ID = '4'
    ALIAS = 'exp4'
    TITLE = 'Weather-regime robustness and mechanism interpretability'
    DESCRIPTION = (
        'Evaluate stratified errors on four weather regimes derived only from '
        'legal future forecast covariates, alongside gate behavior and '
        'normalized attention entropy of covariate interaction.'
    )
    REFERENCE_ARM_ID = 'm_paper_time_llm'

    def build_arms(self, cfg: dict) -> list[ArmSpec]:
        """Build regime comparison arms."""
        del cfg
        return [
            ArmSpec(
                'm_paper_time_llm', 'paper_time_llm', tags=['PAPER_REPRO_LLM']
            ),
            ArmSpec(
                'm_itransformer', 'itransformer', tags=['NON_LLM_BASELINE']
            ),
            ArmSpec(
                'm_modular_legacy_cov', 'scenario_llm',
                overrides={'cov_fusion': {'kind': 'legacy_channel'}},
                tags=['MODULAR_LEGACY_COV'],
            ),
            ArmSpec('m_full_proposed', 'scenario_llm', tags=['PROPOSED_LLM']),
        ]


class Exp5ProtocolSensitivity(Experiment):
    """Exp5: business timing, leakage guard and patch selection sensitivity."""

    EXP_ID = '5'
    ALIAS = 'exp5'
    TITLE = 'Protocol, timing and leakage sensitivity analysis'
    DESCRIPTION = (
        'Compare strict physical-unit scaling and embargoed chronological '
        'splits against explicitly flagged leakage-risk controls, business '
        'lag gap, and validation-selected patch candidates.'
    )
    REFERENCE_ARM_ID = 'p_strict_physical_protocol'

    def build_arms(self, cfg: dict) -> list[ArmSpec]:
        """Build protocol sensitivity arms including validation patch grid."""
        biz_gap = int(cfg['experiments']['exp5']['business_gap_steps'])
        arms = [
            ArmSpec(
                'p_strict_physical_protocol', 'scenario_llm',
                tags=['PROPOSED_LLM', 'STRICT_PROTOCOL'],
            ),
            ArmSpec(
                'p_zscore_source_scaler', 'scenario_llm',
                overrides={'features': {'scaling_mode': 'source_zscore'}},
                tags=['SCALER_VARIANT'],
            ),
            ArmSpec(
                'p_business_gap_protocol', 'scenario_llm',
                overrides={'protocol': {'gap_steps': biz_gap}},
                tags=['BUSINESS_GAP_VARIANT'],
            ),
            ArmSpec(
                'p_no_embargo_control', 'scenario_llm',
                overrides={'protocol': {'embargo_steps': 0}},
                tags=['LEAKAGE_RISK_DIAGNOSTIC', 'NON_PROPOSAL_CONTROL'],
            ),
            ArmSpec(
                'p_random_split_unembargo_control', 'scenario_llm',
                overrides={'protocol': {'split_order': 'random'}},
                tags=['LEAKAGE_RISK_DIAGNOSTIC', 'NON_PROPOSAL_CONTROL'],
            ),
            ArmSpec(
                'p_global_zscore_unsafe_control', 'scenario_llm',
                overrides={
                    'features': {'scaling_mode': 'global_zscore_unsafe'}
                },
                tags=['LEAKAGE_RISK_DIAGNOSTIC', 'NON_PROPOSAL_CONTROL'],
            ),
        ]
        for p_len in cfg['experiments']['exp5']['patch_candidates']:
            p_int = int(p_len)
            arms.append(ArmSpec(
                f'paper_patch_P{p_int}', 'paper_time_llm',
                overrides={
                    'model': {
                        'paper_patch_len': p_int,
                        'paper_stride': max(1, p_int // 6),
                    }
                },
                tags=['PATCH_GRID_ON_VALIDATION'],
            ))
        return arms


class Exp6BackboneGenerality(Experiment):
    """Exp6: factorial generality of TALCA across non-LLM and LLM backbones."""

    EXP_ID = '6'
    ALIAS = 'exp6'
    TITLE = 'Factorial backbone x covariate-module generality test'
    DESCRIPTION = (
        'Cross two backbones (non-LLM Transformer control vs HF LLM) with '
        'three covariate modules (TALCA, legacy channel attention, identity) '
        'to decouple covariate module effectiveness from LLM effectiveness.'
    )
    REFERENCE_ARM_ID = 'f_llm_identity'

    def build_arms(self, cfg: dict) -> list[ArmSpec]:
        """Build 2x3 factorial arm matrix."""
        del cfg
        return [
            ArmSpec(
                'f_nonllm_talca', 'scenario_llm',
                overrides={
                    'model': {'backbone_kind': 'non_llm'},
                    'cov_fusion': {'kind': 'talca'},
                },
                tags=['NON_LLM_CONTROL'],
            ),
            ArmSpec(
                'f_nonllm_legacy', 'scenario_llm',
                overrides={
                    'model': {'backbone_kind': 'non_llm'},
                    'cov_fusion': {'kind': 'legacy_channel'},
                },
                tags=['NON_LLM_CONTROL'],
            ),
            ArmSpec(
                'f_nonllm_identity', 'scenario_llm',
                overrides={
                    'model': {'backbone_kind': 'non_llm'},
                    'cov_fusion': {'kind': 'identity'},
                },
                tags=['NON_LLM_CONTROL'],
            ),
            ArmSpec(
                'f_llm_talca', 'scenario_llm',
                overrides={'cov_fusion': {'kind': 'talca'}}, tags=['LLM'],
            ),
            ArmSpec(
                'f_llm_legacy', 'scenario_llm',
                overrides={'cov_fusion': {'kind': 'legacy_channel'}},
                tags=['LLM'],
            ),
            ArmSpec(
                'f_llm_identity', 'scenario_llm',
                overrides={'cov_fusion': {'kind': 'identity'}}, tags=['LLM'],
            ),
        ]


EXPERIMENT_CLASSES = (
    Exp1MainBenchmark,
    Exp2AttributionAblation,
    Exp3ZeroFewShotTransfer,
    Exp4RegimeMechanism,
    Exp5ProtocolSensitivity,
    Exp6BackboneGenerality,
)

EXPERIMENT_REGISTRY = {cls.EXP_ID: cls for cls in EXPERIMENT_CLASSES}
EXPERIMENT_ALIASES = {cls.ALIAS: cls.EXP_ID for cls in EXPERIMENT_CLASSES}


def resolve_experiment_ids(spec: str) -> list[str]:
    """
    Parse user --exp specification into canonical ordered experiment ids.

    Args:
        spec (str): Examples 'all', '1', '1,3', 'exp2,4'.

    Returns:
        list[str]: Sorted unique canonical experiment ids ('1'..'6').

    Raises:
        ValueError: If an unknown experiment identifier is requested.
    """
    raw = str(spec).strip().lower()
    if not raw:
        return []
    if raw == 'all':
        return sorted(EXPERIMENT_REGISTRY.keys(), key=int)
    ids = set()
    for token in raw.split(','):
        tok = token.strip()
        if not tok:
            continue
        if tok in EXPERIMENT_REGISTRY:
            ids.add(tok)
        elif tok in EXPERIMENT_ALIASES:
            ids.add(EXPERIMENT_ALIASES[tok])
        else:
            raise ValueError(
                f'Unknown experiment id {tok!r}; use 1-6, exp1-exp6 or all.'
            )
    return sorted(ids, key=int)
