# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Merge the extended metrics and the CI table into one final 87-fold table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / 'projects/pv_pvod_day_ahead/reports'
EXT = REPORTS / 'method_metrics_extended.csv'
BENCH = REPORTS / 'method_benchmark.csv'
OUT = REPORTS / 'nondeep_benchmark_87fold.csv'
ROLE = {
    'lgbm_full': 'baseline', 'lgbm_phys': 'baseline',
    'lgbm_swdown': 'baseline', 'linear_sw_cosz': 'baseline',
    'linear_swdown': 'baseline', 'nwp_direct': 'baseline',
    'climatology': 'baseline', 'xgboost_full': 'method_control',
    'random_forest_full': 'method_control',
    'dlinear_exog': 'method_control_adapted',
    'linear_full14': 'diagnostic', 'lgbm_full_p48': 'exploratory_posthoc',
}
COLS = ['method', 'role', 'n', 'rmse_mw', 'mae_mw', 'bias_mw', 'r2',
        'nrmse_cap_pct', 'ci_low', 'ci_high', 'nrmse_mean_pct',
        'wape_pct', 'smape_pct', 'acc_daymean_pct', 'pearson_r',
        'skill_vs_linear_sw_cosz_pct', 'skill_vs_climatology_pct',
        'n_folds', 'seed']


def main() -> None:
    ext = pd.read_csv(EXT).rename(columns={'model': 'method'})
    bench = pd.read_csv(BENCH).drop(columns=['mae_mw', 'bias_mw', 'r2',
                                              'nrmse_cap_pct'])
    ext = ext.merge(bench, on=['method', 'n'], validate='one_to_one')
    ext['role'] = ext['method'].map(ROLE)
    if ext.role.isna().any():
        raise ValueError(ext.loc[ext.role.isna(), 'method'].tolist())
    out = ext[COLS].sort_values('nrmse_cap_pct').reset_index(drop=True)
    out.to_csv(OUT, index=False)
    print(out.round(2).to_string(index=False))
    print('wrote', OUT, 'rows', len(out))


if __name__ == '__main__':
    main()
