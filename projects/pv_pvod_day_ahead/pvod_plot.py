# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-24
# @author yinlb
"""Draw the PVOD overall nRMSE comparison with target-day bootstrap CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = (
    ROOT / 'work' / 'pv_public' / 'reports' / 'business_day_ahead'
)
VALID_MODELS = [
    'lgbm_full',
    'lgbm_phys',
    'lgbm_swdown',
    'linear_sw_cosz',
    'linear_swdown',
    'nwp_direct',
    'climatology',
]


def main() -> None:
    """Read the main result tables and write one bar chart."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--report-dir', type=Path, default=DEFAULT_REPORT)
    parser.add_argument('--valid-only', action='store_true')
    parser.add_argument('--out-name', default='nrmse_overall.png')
    parser.add_argument('--title', default='')
    args = parser.parse_args()
    report = args.report_dir
    overall = pd.read_csv(report / 'metrics_overall.csv')
    ci = pd.read_csv(report / 'bootstrap_nrmse.csv')
    data = overall.merge(
        ci[['model', 'ci_low', 'ci_high']], on='model', how='left'
    ).sort_values('nrmse_cap_pct', ascending=False)
    if args.valid_only:
        data = data[data['model'].isin(VALID_MODELS)].copy()
    colors = {
        'lgbm_full': '#1f4e79',
        'lgbm_resid': '#2e86c1',
        'lgbm_persist': '#5dade2',
        'linear_sw_persist': '#e67e22',
        'linear_sw_cosz_persist': '#f0b27a',
        'linear_sw_cosz': '#e67e22',
    }
    colors = [colors.get(model, '#999999') for model in data['model']]
    fig, axis = plt.subplots(figsize=(8.5, 5.5))
    ypos = list(range(len(data)))
    axis.barh(ypos, data['nrmse_cap_pct'], color=colors)
    axis.errorbar(
        data['nrmse_cap_pct'], ypos,
        xerr=[
            data['nrmse_cap_pct'] - data['ci_low'],
            data['ci_high'] - data['nrmse_cap_pct'],
        ],
        fmt='none', ecolor='#333333', capsize=3, linewidth=1,
    )
    axis.set_yticks(ypos)
    axis.set_yticklabels(data['model'], fontsize=8)
    axis.set_xlabel(
        'Daytime nRMSE (% of nameplate capacity); lower is better'
    )
    title = args.title
    summary_path = report / 'summary.json'
    if not title and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        title = (
            f"PVOD v5 monthly rolling: {summary['n_stations']} stations, "
            f"{summary['n_folds']} folds, {summary['n_rows']:,} rows"
        )
    axis.set_title(title or 'PVOD v5 monthly rolling nRMSE')
    for y, value, high in zip(
        ypos, data['nrmse_cap_pct'], data['ci_high']
    ):
        axis.text(high + 0.2, y, f'{value:.2f}', va='center', fontsize=8)
    axis.set_xlim(0, float(data['ci_high'].max()) * 1.12)
    fig.tight_layout()
    fig.savefig(report / args.out_name, dpi=160)
    plt.close(fig)
    print('wrote', report / args.out_name)


if __name__ == '__main__':
    main()
