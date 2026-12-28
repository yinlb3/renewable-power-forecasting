# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Re-run the PVOD authors' official Kpv case study (Demo_Kpv.py).

This calls the cloned, unmodified author class `demo_K_PV` for station07
on 2019-03-17 to 2019-03-19. The only workaround is outside the author
files: a vendored pvlib 0.8.1 is patched for NumPy 2 / pandas 3 (see
author_rep/README.md). Run via sibling run_cases.py (sets child PYTHONPATH
automatically) or set PYTHONPATH to vendor and cloned src directories.
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'config.yaml'


def _load_config(path: Path) -> dict:
    """Load YAML and resolve paths against the repository root."""
    with Path(path).open(encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    for key, value in cfg['paths'].items():
        cfg['paths'][key] = (ROOT / value).resolve()
    return cfg


def main() -> None:
    """Run the official demo and write timeseries, metrics and figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = _load_config(args.config)
    paths = cfg['paths']
    demo = cfg['demo']
    report = paths['reports']
    report.mkdir(parents=True, exist_ok=True)
    # The author method reads ../datasets/McClear/...; chdir into src only
    # for the call.  The original files in the clone stay unmodified.
    with contextlib.chdir(paths['src']):
        import Demo_Kpv
        kpv = Demo_Kpv.demo_K_PV(
            path=str(paths['raw_data']).replace('\\', '/') + '/',
            timezone='UTC+8',
        )
        ori_data = kpv.select_daterange(
            station_id=int(demo['station_id']),
            start_date=demo['start_bjt'],
            end_date=demo['end_bjt'],
        )
        v_kpv, v_ac, v_power, v_time = kpv.range_calc_KPV(
            ori_data=ori_data, start=0, end=len(ori_data)
        )
        n = len(v_ac)
        times = pd.to_datetime(ori_data['date_time']).iloc[:n]
        out = pd.DataFrame({
            'valid_bjt': times.astype(str).to_numpy(),
            'day': times.dt.strftime('%Y-%m-%d').to_numpy(),
            'power_mw': np.asarray(v_power.iloc[:n], dtype='float64'),
            'pv_clr_mw': np.asarray(v_ac, dtype='float64'),
            'kpv': np.asarray(v_kpv, dtype='float64'),
        })
        out.to_csv(report / 'demo_baseline_timeseries.csv', index=False)

        day_rows = []
        for day, group in out.groupby('day', sort=True):
            daylight = group['pv_clr_mw'] > 1.0
            active = group.loc[daylight]
            error = group['power_mw'] - group['pv_clr_mw']
            day_rows.append({
                'day': day,
                'n_rows': int(len(group)),
                'n_daylight_ac_gt_1mw': int(daylight.sum()),
                'kpv_mean': float(active['kpv'].mean()),
                'kpv_median': float(active['kpv'].median()),
                'kpv_min': float(active['kpv'].min()),
                'kpv_max': float(active['kpv'].max()),
                'power_mean_mw': float(group['power_mw'].mean()),
                'power_max_mw': float(group['power_mw'].max()),
                'pv_clr_mean_mw': float(group['pv_clr_mw'].mean()),
                'pv_clr_max_mw': float(group['pv_clr_mw'].max()),
                'rmse_mw': float(np.sqrt(np.mean(error ** 2))),
                'mae_mw': float(np.mean(np.abs(error))),
            })
        day_table = pd.DataFrame(day_rows)
        day_table.to_csv(report / 'demo_baseline_daily.csv', index=False)

        summary = {
            'source': 'PVOD authors Demo_Kpv.py / demo_K_pv.ipynb',
            'station_id': int(demo['station_id']),
            'start_bjt': demo['start_bjt'],
            'end_bjt': demo['end_bjt'],
            'n_values_ac': int(n),
            'n_power_values': int(len(v_power)),
            'n_kpv_nonzero': int((out['kpv'] > 0).sum()),
            'n_kpv_zero': int((out['kpv'] == 0).sum()),
            'pv_clr_peak_mw': float(out['pv_clr_mw'].max()),
            'power_peak_mw': float(out['power_mw'].max()),
            'kpv_peak': float(out['kpv'].max()),
            'kpv_baseline_definition': (
                'power / (mc.ac/1e6 * 135), 0 if ac_i <= 1'
            ),
            'days': day_rows,
        }
        (report / 'demo_baseline_summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=1) + '\n',
            encoding='utf-8',
        )

        # Use the author's own plotting methods, then save the current fig.
        kpv.plot_clr(
            power=v_power, pltac=v_ac, tmp_time=v_time,
            start=0, end=len(ori_data),
        )
        plt.gcf().savefig(report / 'demo_baseline_clr.png', dpi=150)
        plt.close('all')
        kpv.plot_kpv(
            K_pv=v_kpv, tmp_time=v_time,
            start=0, end=len(ori_data),
        )
        plt.gcf().savefig(report / 'demo_baseline_kpv.png', dpi=150)
        plt.close('all')

    print('reproduction values:', json.dumps(summary)[:700])
    print('wrote', report / 'demo_baseline_timeseries.csv')


if __name__ == '__main__':
    main()
