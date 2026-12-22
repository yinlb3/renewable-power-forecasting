# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Write the PVOD method candidate register (screening, 2026-12-22).

Citation counts are OpenAlex `cited_by_count` for the paper record,
retrieved on 2026-12-22. Code commits and licences come from the GitHub
API on the same date.  They are screening metadata, not quality scores.
Domain-paper (field) baselines take priority over generic method controls.
"""

from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).with_name('method_register.csv')
CITE_DATE = '2026-12-22'
SOURCE = 'OpenAlex API cited_by_count'
ZJU = 'https://github.com/ZjuMachine/PV-power'
ZJU_COMMIT = 'bfd6bd5080ee33f2fff0395fd0c394c9ab8fcb2a'
TSLIB = 'https://github.com/thuml/Time-Series-Library'
TSLIB_COMMIT = '4e938a1767106324dd753b2a44832bf870a0252e'

FIELDS = [
    'candidate_id', 'method', 'family', 'paper', 'year', 'doi_or_url',
    'openalex_id', 'citation_count', 'citation_source', 'citation_date',
    'official_code_url', 'code_commit', 'license', 'uses_pvod',
    'inputs', 'horizon', 'split', 'reported_metric', 'compute_need',
    'decision', 'reason',
]

# Shared wording for generic sequence models wired to PVOD by the
# 2026 Nature Communications repository (method controls, not field).
SEQ_INPUTS = 'historical power + NWP sequence (repo switches); exact set TBD'
SEQ_HORIZON = 'repo 4h-7d; this task = next day (96 steps)'
SEQ_SPLIT = (
    '2026 repo split not yet transcribed; '
    'unified = 87-fold business_day_ahead'
)
SEQ_METRIC = '2026 NC tables; not yet extracted'
SEQ_COMPUTE = 'GPU expected; repo README mentions A100 40/80 GB'
SEQ_USES = 'yes: wired in ZjuMachine PV-power baseline'
GENERIC_HOLD = 'method_control_hold'


def _seq(**kw: object) -> dict[str, object]:
    row = {
        'family': 'deep-sequence', 'uses_pvod': SEQ_USES,
        'inputs': SEQ_INPUTS, 'horizon': SEQ_HORIZON,
        'split': SEQ_SPLIT, 'reported_metric': SEQ_METRIC,
        'compute_need': SEQ_COMPUTE, 'citation_source': SOURCE,
        'citation_date': CITE_DATE,
    }
    row.update(kw)
    return row


ROWS = [
    _seq(
        candidate_id='patchtst', method='PatchTST', year=2023,
        paper='A Time Series is Worth 64 Words: Long-term Forecasting '
              'with Transformers',
        doi_or_url='https://doi.org/10.48550/arXiv.2211.14730',
        openalex_id='W4310416691', citation_count=7445,
        official_code_url='https://github.com/yuqinie98/PatchTST',
        code_commit='204c21efe0b39603ad6e2ca640ef5896646ab1a9',
        license='Apache-2.0', decision='blocked_cpu_smoke',
        reason='generic method control (not a field-paper baseline); '
               '1 epoch CPU smoke took 20.9 min; full run blocked on CPU '
               'policy (1 station x 1 horizon x 100 epochs ~33h)',
    ),
    _seq(
        candidate_id='timesnet', method='TimesNet', year=2023,
        paper='TimesNet: Temporal 2D-Variation Modeling for General '
              'Time Series Analysis',
        doi_or_url='https://doi.org/10.48550/arXiv.2210.02186',
        openalex_id='W4303438998', citation_count=4577,
        official_code_url=TSLIB, code_commit=TSLIB_COMMIT,
        license='MIT', decision=GENERIC_HOLD,
        reason='generic method control only; deferred behind '
               'field-paper baselines; CPU budget likely insufficient',
    ),
    _seq(
        candidate_id='timemixer', method='TimeMixer', year=2024,
        paper='TimeMixer: Decomposable Multiscale Mixing for Time '
              'Series Forecasting',
        doi_or_url='https://doi.org/10.48550/arXiv.2405.14616',
        openalex_id='W4398836644', citation_count=1992,
        official_code_url='https://github.com/kwuking/TimeMixer',
        code_commit='e24610583b36fdd8c76cc17a8df4e65759a5f460',
        license='Apache-2.0', decision=GENERIC_HOLD,
        reason='generic method control only; deferred behind '
               'field-paper baselines; CPU budget likely insufficient',
    ),
    _seq(
        candidate_id='itransformer', method='iTransformer', year=2024,
        paper='iTransformer: Inverted Transformers Are Effective '
              'for Time Series Forecasting',
        doi_or_url='https://doi.org/10.48550/arXiv.2310.06625',
        openalex_id='W4387561305', citation_count=4347,
        official_code_url='https://github.com/thuml/iTransformer',
        code_commit='c2426e68ca13f74aaec08045c5c724d8ad328124',
        license='MIT', decision=GENERIC_HOLD,
        uses_pvod='partial: model file exists in ZjuMachine repo; no '
                  'dedicated use script in README',
        reason='generic method control only; deferred behind '
               'field-paper baselines',
    ),
    _seq(
        candidate_id='crossformer', method='Crossformer', year=2023,
        paper='Crossformer: Transformer Utilizing Cross-Dimension '
              'Dependency for Multivariate Time Series Forecasting',
        doi_or_url='https://openreview.net/forum?id=vSVLM2j9eie',
        openalex_id='W7239459636', citation_count=302,
        official_code_url='https://github.com/Thinklab-SJTU/Crossformer',
        code_commit='c10c8eadb153d1dd9798250967747ca3ebb81383',
        license='Apache-2.0', decision=GENERIC_HOLD,
        reason='generic method control only; deferred behind '
               'field-paper baselines',
    ),
    {
        'candidate_id': 'transformer2017', 'method': 'Transformer',
        'family': 'deep-sequence',
        'paper': 'Attention Is All You Need', 'year': 2017,
        'doi_or_url': 'https://doi.org/10.48550/arXiv.1706.03762',
        'openalex_id': 'W2626778328', 'citation_count': 136771,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': ZJU, 'code_commit': ZJU_COMMIT,
        'license': 'Apache-2.0',
        'uses_pvod': 'yes: ZjuMachine use_transformer.py baseline',
        'inputs': SEQ_INPUTS, 'horizon': SEQ_HORIZON,
        'split': SEQ_SPLIT, 'reported_metric': SEQ_METRIC,
        'compute_need': SEQ_COMPUTE, 'decision': GENERIC_HOLD,
        'reason': 'generic architecture reference only (method control), '
                  'not a field-paper baseline; deferred',
    },
    {
        'candidate_id': 'dlinear', 'method': 'DLinear',
        'family': 'linear-sequence',
        'paper': 'Are Transformers Effective for Time Series Forecasting?',
        'year': 2023,
        'doi_or_url': 'https://doi.org/10.1609/aaai.v37i9.26317',
        'openalex_id': 'W4382203079', 'citation_count': 6708,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'https://github.com/cure-lab/LTSF-Linear',
        'code_commit': '0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6',
        'license': 'Apache-2.0',
        'uses_pvod': 'no direct adapter; exogenous-feature adaptation',
        'inputs': '96x14 per-day sequence of the same NWP/time features',
        'horizon': 'next day (96 steps)',
        'split': 'same 87 business_day_ahead; n=104467 daytime rows '
                 '(1 partial station-day dropped)',
        'reported_metric': 'original paper no PVOD; our 16.74% nRMSE',
        'compute_need': 'CPU; 100 epochs',
        'decision': 'reproduced_unified',
        'reason': 'method-control adaptation completed: nRMSE 16.74% '
                  '(CI 16.16-17.30); worse than linear_sw_cosz; not '
                  'the original univariate setting, not field baseline',
    },
    {
        'candidate_id': 'tft', 'method': 'Temporal Fusion Transformer',
        'family': 'deep-sequence',
        'paper': 'Temporal Fusion Transformers for Interpretable '
                 'Multi-horizon Time Series Forecasting',
        'year': 2021,
        'doi_or_url': 'https://doi.org/10.1016/j.ijforecast.2021.03.012',
        'openalex_id': 'W2996331899', 'citation_count': 5811,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'https://github.com/google-research/'
                             'google-research/tree/master/tft',
        'code_commit': '49a903f099d140bc4793760b115ded6cc2845e2b',
        'license': 'Apache-2.0', 'uses_pvod': 'no direct adapter found',
        'inputs': 'static covariates + past observed + known future',
        'horizon': 'multi-horizon; adapt to next day (96 steps)',
        'split': SEQ_SPLIT, 'reported_metric': 'not PVOD-specific',
        'compute_need': 'moderate GPU; older TF implementation',
        'decision': GENERIC_HOLD,
        'reason': 'generic architecture method control only; deferred '
                  'behind field-paper baselines',
    },
    {
        'candidate_id': 'lstm', 'method': 'LSTM',
        'family': 'classic-sequence',
        'paper': 'Long Short-Term Memory', 'year': 1997,
        'doi_or_url': 'https://doi.org/10.1162/neco.1997.9.8.1735',
        'openalex_id': 'W2064675550', 'citation_count': 141369,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': TSLIB, 'code_commit': TSLIB_COMMIT,
        'license': 'MIT', 'uses_pvod': 'no direct adapter; TSLib reference',
        'inputs': 'PVOD sequence (power + NWP) window',
        'horizon': 'next day (96 steps)', 'split': SEQ_SPLIT,
        'reported_metric': 'not PVOD-specific',
        'compute_need': 'GPU recommended; CPU possible at small size',
        'decision': GENERIC_HOLD,
        'reason': 'generic sequence method control only; deferred '
                  'behind field-paper baselines',
    },
    {
        'candidate_id': 'xgboost', 'method': 'XGBoost',
        'family': 'tabular-ml',
        'paper': 'XGBoost: A Scalable Tree Boosting System', 'year': 2016,
        'doi_or_url': 'https://doi.org/10.1145/2939672.2939785',
        'openalex_id': 'W2295598076', 'citation_count': 83172,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'https://github.com/dmlc/xgboost',
        'code_commit': '59566b5ddd6ebd4c2b9433e957fc9bf5c545a673',
        'license': 'Apache-2.0',
        'uses_pvod': 'no; same tabular features as our LGBM baseline',
        'inputs': 'same 14-feature lgbm_full set', 'horizon': 'next day',
        'split': '87-fold business_day_ahead', 'reported_metric': '14.06%',
        'compute_need': 'CPU', 'decision': 'reproduced_unified',
        'reason': 'method control (generic ML, not field baseline): '
                  'business_day_ahead 87 folds nRMSE 14.06 (CI '
                  '13.56-14.60); ties linear_sw_cosz, trails lgbm_full '
                  'by 1.13pp; fixed typical params, one seed',
    },
    {
        'candidate_id': 'random_forest', 'method': 'Random Forest',
        'family': 'tabular-ml', 'paper': 'Random Forests', 'year': 2001,
        'doi_or_url': 'https://doi.org/10.1023/A:1010933404324',
        'openalex_id': 'W2911964244', 'citation_count': 179570,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'https://github.com/scikit-learn/'
                             'scikit-learn',
        'code_commit': '3426b1c6a974eff135d8a36291f96203fad0a4db',
        'license': 'BSD-3-Clause',
        'uses_pvod': 'no; adapter with our tabular features',
        'inputs': 'same 14-feature lgbm_full set', 'horizon': 'next day',
        'split': '87-fold business_day_ahead', 'reported_metric': '13.84%',
        'compute_need': 'CPU', 'decision': 'reproduced_unified',
        'reason': 'method control (generic ML, not field baseline): '
                  'business_day_ahead 87 folds nRMSE 13.84 (CI '
                  '13.36-14.34); ties linear_sw_cosz, trails lgbm_full '
                  'by 0.90pp; fixed typical params, one seed',
    },
    {
        'candidate_id': 'lightgbm', 'method': 'LightGBM',
        'family': 'tabular-ml',
        'paper': 'LightGBM: A Highly Efficient Gradient Boosting '
                 'Decision Tree', 'year': 2017,
        'doi_or_url': 'https://openalex.org/W2768348081',
        'openalex_id': 'W2768348081', 'citation_count': 25609,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'https://github.com/microsoft/LightGBM',
        'code_commit': '', 'license': 'MIT',
        'uses_pvod': 'yes: existing lgbm_* baselines',
        'inputs': '7 NWP + time/geometry + cs_index + temp_cell',
        'horizon': 'next day (96 steps)',
        'split': '87-fold business_day_ahead',
        'reported_metric': '12.93% (full, 95% CI 12.46-13.40)',
        'compute_need': 'CPU (done)', 'decision': 'existing',
        'reason': 'already our internal baseline; generic ML baseline, '
                  'not a domain field-paper reproduction',
    },
    {
        'candidate_id': 'tao2024_transformer_variant',
        'method': 'PTFNet (Tao et al.)',
        'family': 'domain-pv', 'paper': 'Operational day-ahead '
        'photovoltaic power forecasting based on transformer variant',
        'year': 2024,
        'doi_or_url': 'https://doi.org/10.1016/j.apenergy.2024.123825',
        'openalex_id': 'W4400482398', 'citation_count': 126,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'none found in GitHub search 2026-12-22',
        'code_commit': '', 'license': 'unknown',
        'uses_pvod': 'yes: PVOD stations 01 and 08 (paper says id=1,8)',
        'inputs': 'past LMD + next-day NWP + 6 physics-model features',
        'horizon': '24/36/40 h at 15 min; last 24 h of 40 h submitted',
        'split': '7:1:2; text does not state chronological or random',
        'reported_metric': 'RMSE/MAE/R2/ACC; not yet transcribed',
        'compute_need': 'PyTorch; GPU expected; CPU cost must be smoked',
        'decision': 'field_baseline_candidate',
        'reason': 'domain field-paper baseline priority: PVOD S1/S8 '
                  'confirmed from full text; no public code, implement '
                  'from paper; LMD window must be clipped to D-1 08:00 '
                  'visibility; 7:1:2 ordering unclear, state assumption',
    },
    {
        'candidate_id': 'fine_grained_attention_2023',
        'method': 'fine-grained temporal + cloud-coverage attention',
        'family': 'domain-pv', 'paper': 'Day-Ahead PV Power Forecasting '
        'Model Based on Fine-Grained Temporal Attention and '
        'Cloud-Coverage Spatial Attention', 'year': 2023,
        'doi_or_url': 'https://doi.org/10.1109/TSTE.2023.3326887',
        'openalex_id': 'W4387885884', 'citation_count': 55,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'none found in GitHub search 2026-12-22',
        'code_commit': '', 'license': 'unknown',
        'uses_pvod': 'yes: PVOD [33]; text says 15 sites, PVOD has 10',
        'inputs': '7-day irradiance/power + next-day NWP + last-day '
                  'irradiance from 6 neighbour sites',
        'horizon': 'day-ahead; daytime 05:00-19:45 only',
        'split': 'train 2018-07 to 2019-01; test 2019-02 to 2019-04',
        'reported_metric': 'RMSE/MAE; not yet transcribed',
        'compute_need': 'not extracted', 'decision': 'hold_data_conflict',
        'reason': 'domain field paper, but data mapping fails: text says '
                  '15 candidate sites and 6 neighbours within 50 km, '
                  'PVOD v5 has 10 stations and target is unknown',
    },
    {
        'candidate_id': 'cdg_2024', 'method': 'CDG (corrected NWP + '
        'domain generalization)', 'family': 'domain-pv',
        'paper': 'Day-ahead photovoltaic power forecasting based on '
        'corrected numeric weather prediction and domain generalization',
        'year': 2025,
        'doi_or_url': 'https://doi.org/10.1016/j.enbuild.2024.115212',
        'openalex_id': 'W4405929239', 'citation_count': 32,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'none found in GitHub search 2026-12-22',
        'code_commit': '', 'license': 'unknown',
        'uses_pvod': 'yes: PVOD stations 00/01/02/04/07/08',
        'inputs': '14-day history LMD+NWP; next-day NWP; 96 steps',
        'horizon': 'next day 00:00-23:45 (96 steps)',
        'split': 'time order: train<2019-04-01; val 2019-04; '
                 'test>=2019-05-01',
        'reported_metric': 'MAE/RMSE/R2 per station; not extracted',
        'compute_need': 'PyTorch; RTX 2080 Ti; 5 runs per result',
        'decision': 'field_baseline_candidate',
        'reason': 'domain field-paper baseline candidate: PVOD 6 sites '
                  'and clean time split confirmed; complex model (Bi-LSTM '
                  '+ NWP correction + domain generalization) and 14-day '
                  'LMD window needs D-1 08:00 visibility check; no code',
    },
    {
        'candidate_id': 'mstfcn_2025', 'method': 'MSTFCN',
        'family': 'domain-pv', 'paper': 'Day-ahead photovoltaic power '
        'forecasting with multi-source temporal-feature convolutional '
        'networks', 'year': 2025,
        'doi_or_url': 'https://doi.org/10.1186/s42162-025-00531-7',
        'openalex_id': 'W4410429777', 'citation_count': 22,
        'citation_source': SOURCE, 'citation_date': CITE_DATE,
        'official_code_url': 'none found in GitHub search 2026-12-22',
        'code_commit': '', 'license': 'unknown',
        'uses_pvod': 'yes: PVOD station01 and station08 only',
        'inputs': 'last 24 h LMD + next 24 h NWP -> next 24 h power; '
                  'optional FMD augmentation',
        'horizon': 'next-day 96 steps',
        'split': '7:1:2; text does not state chronological or random',
        'reported_metric': 'MAE/RMSE/nRMSE/ACC; not fully extracted',
        'compute_need': 'PyTorch 2.5.1; CPU smoke first',
        'decision': 'field_baseline_candidate',
        'reason': 'suggested first domain baseline to implement: '
                  'moderate-complexity CNN, PVOD S1/S8 and input windows '
                  'detailed in full text; no code; clip LMD history to '
                  'business visibility and state 7:1:2 assumption',
    },
    _seq(
        candidate_id='cross_unet_2026', method='Cross-Unet',
        family='domain-pv',
        year=2026,
        paper='Rethinking the use of deep learning methods for '
              'photovoltaic power forecasting',
        doi_or_url='https://doi.org/10.1038/s41467-026-73817-3',
        openalex_id='W7164552970', citation_count=12,
        official_code_url=ZJU, code_commit=ZJU_COMMIT,
        license='Apache-2.0',
        uses_pvod='yes: 4 PVOD stations in the 2026 paper',
        decision='field_candidate_hold',
        reported_metric='2026 NC tables; not extracted',
        reason='field-paper method (2026 NC, not high-cited yet); hold '
               'because S-2 station conflict (paper station04 vs repo '
               'station01) is unresolved and full CPU training is '
               'compute-blocked',
    ),
]


def main() -> None:
    """Write the CSV and print field-baseline candidates."""
    for row in ROWS:
        for field in FIELDS:
            row.setdefault(field, '')
    with OUT.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=FIELDS, lineterminator='\n'
        )
        writer.writeheader()
        writer.writerows(ROWS)
    print('wrote', OUT, 'rows', len(ROWS))
    print('field_baseline_candidates:',
          [r['candidate_id'] for r in ROWS
           if r['decision'] == 'field_baseline_candidate'])


if __name__ == '__main__':
    main()
