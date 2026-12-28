# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Audit apparent bugs in the PVOD authors' Kpv demo and rerun variants.

The baseline is the unmodified official Demo_Kpv pipeline (only the
NumPy 2 / pandas 3 compatibility patches in the vendored pvlib and the
np.NaN alias patch in the cloned repository). Variants change one
questionable choice at a time and finally a metadata-consistent
reconstruction is reported.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path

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


def _day_stats(
    ac_mw: np.ndarray,
    power: np.ndarray,
    days: pd.Series,
) -> list[dict]:
    """Summarise Kpv and errors for each target day."""
    frame = pd.DataFrame({
        'day': days.to_numpy(), 'ac': ac_mw, 'power': power,
    })
    frame['kpv'] = np.where(
        frame['ac'] > 1.0, frame['power'] / frame['ac'], 0.0
    )
    rows = []
    for day, group in frame.groupby('day', sort=True):
        active = group[group['ac'] > 1.0]
        err = group['power'] - group['ac']
        rows.append({
            'day': day,
            'n_daylight': int(len(active)),
            'kpv_mean': float(active['kpv'].mean()),
            'kpv_median': float(active['kpv'].median()),
            'kpv_min': float(active['kpv'].min()),
            'kpv_max': float(active['kpv'].max()),
            'rmse_mw': float(np.sqrt(np.mean(err ** 2))),
            'mae_mw': float(np.mean(np.abs(err))),
        })
    return rows


def _variant_row(
    name: str,
    ac_raw: np.ndarray,
    scale: float,
    power: np.ndarray,
    days: pd.Series,
    note: str,
) -> dict:
    """Return one variant summary row from unscaled pvlib AC values."""
    ac_mw = np.asarray(ac_raw, dtype='float64') / 1e6 * scale
    stats = _day_stats(ac_mw, power, days)
    row = {
        'variant': name,
        'scale': scale,
        'pv_clr_peak_mw': float(ac_mw.max()),
        'note': note,
    }
    for item in stats:
        suffix = item['day'].replace('-', '')
        row[f'k_median_{suffix}'] = item['kpv_median']
        row[f'k_mean_{suffix}'] = item['kpv_mean']
        row[f'rmse_{suffix}'] = item['rmse_mw']
    return row


def main() -> None:
    """Run the official counts, QC checks, and the variant audit."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = _load_config(args.config)
    paths = cfg['paths']
    demo = cfg['demo']
    report = paths['reports']
    report.mkdir(parents=True, exist_ok=True)
    raw_dir = str(paths['raw_data']).replace('\\', '/') + '/'

    # 1. Reproduce the official SampleCode record counts and QC counts.
    old_cwd = os.getcwd()
    try:
        os.chdir(paths['src'])
        from pvodataset import PVODataset
        raw_set = PVODataset(
            path=raw_dir, timezone='UTC+8', qc=False
        )
        qc_set = PVODataset(
            path=raw_dir, timezone='UTC+8', qc=True
        )
        raw_counts = [int(len(raw_set.read_ori_data(i))) for i in range(10)]
        qc_counts = [int(len(qc_set.read_ori_data(i))) for i in range(10)]

        # The case-study module, imported after chdir.
        import Demo_Kpv
        kpv = Demo_Kpv.demo_K_PV(
            path=raw_dir, timezone='UTC+8'
        )
        ori = kpv.select_daterange(
            station_id=int(demo['station_id']),
            start_date=demo['start_bjt'],
            end_date=demo['end_bjt'],
        )
        weather = kpv.read_weather()
        mc = kpv.init_PV_sys()
    finally:
        os.chdir(old_cwd)

    counts = pd.DataFrame({
        'station': [f'station{i:02d}' for i in range(10)],
        'raw_rows': raw_counts,
        'author_qc_rows': qc_counts,
    })
    counts.to_csv(report / 'official_record_counts.csv', index=False)
    n_raw = int(sum(raw_counts))
    n_qc = int(sum(qc_counts))
    assert n_raw == int(demo['reported_total_rows'])
    assert n_qc == int(demo['reported_qc_rows'])

    # 2. Check the QC threshold: the author code declares E_0n=1367 but
    # uses lmd_diffuseirrad in its place in two inequalities.
    proc = pd.read_parquet(paths['processed'])
    ghi = proc['lmd_totalirrad'].to_numpy('float64')
    dhi = proc['lmd_diffuseirrad'].to_numpy('float64')
    cosz = proc['cosz'].to_numpy('float64')
    el = 1367.0 * np.cos(np.deg2rad(33.0)) ** 1.2
    fixed_33 = (
        (ghi >= -4)
        & (ghi <= 1.5 * el + 100.0)
        & (dhi >= -4)
        & (dhi <= 0.95 * el + 50.0)
        & (ghi > 50.0)
    )
    el_sun = 1367.0 * np.clip(cosz, 0, None) ** 1.2
    fixed_sun = (
        (ghi >= -4)
        & (ghi <= 1.5 * el_sun + 100.0)
        & (dhi >= -4)
        & (dhi <= 0.95 * el_sun + 50.0)
        & (ghi > 50.0)
    )
    qc_check = pd.DataFrame([
        {'variant': 'author_qc_steps_as_written', 'n_rows': n_qc},
        {'variant': 'replace_DHI_by_E0n_fixed_Z33',
         'n_rows': int(fixed_33.sum())},
        {'variant': 'replace_DHI_by_E0n_actual_solar_zenith',
         'n_rows': int(fixed_sun.sum())},
    ])
    qc_check.to_csv(report / 'qc_threshold_check.csv', index=False)

    # 3. Re-run the Demo_Kpv case with one change at a time.
    target_days = (
        pd.to_datetime(ori['date_time']).iloc[:192]
        .reset_index(drop=True).dt.strftime('%Y-%m-%d')
    )
    power = ori['power'].iloc[:192].to_numpy('float64')
    base_ac = mc.ac.to_numpy('float64')
    rows = [
        _variant_row(
            'as_published_compat_fixed', base_ac, 135.0, power,
            target_days,
            'original 2018 index, 2019-03-17-19 file, tilt 36.64, '
            'default T/W, 135 scaling',
        )
    ]

    # (a) Fix only the year in the weather index.
    w_year = weather.copy()
    w_year.index = pd.date_range(
        '2019-03-16 16:00', periods=len(weather), freq='15min',
        tz='UTC',
    )
    mc.run_model(w_year)
    rows.append(_variant_row(
        'fix_index_year', mc.ac.to_numpy('float64'), 135.0,
        power, target_days, 'only the hard-coded 2018 -> 2019',
    ))

    # (b) Use the correctly aligned slice from the full McClear file.
    full = pd.read_csv(
        paths['datasets'] / 'McClear' / 's7_clr_data.csv'
    )
    full['date'] = pd.to_datetime(full['date'], utc=True)
    lo = pd.Timestamp('2019-03-16 16:00', tz='UTC')
    hi = pd.Timestamp('2019-03-18 15:45', tz='UTC')
    part = full[(full['date'] >= lo) & (full['date'] <= hi)].copy()
    w_slice = pd.DataFrame({
        'ghi': part['GHI'].to_numpy('float64'),
        'dni': part['BNI'].to_numpy('float64'),
        'dhi': part['DHI'].to_numpy('float64'),
    }, index=part['date'])
    mc.run_model(w_slice)
    rows.append(_variant_row(
        'fix_time_alignment', mc.ac.to_numpy('float64'), 135.0,
        power, target_days,
        '2019 index + correctly dated McClear slice; still raw units',
    ))

    # (c) Use the metadata tilt 31 degrees, not the overwritten 36.64.
    mc.system.surface_tilt = 31.0
    mc.run_model(w_slice)
    rows.append(_variant_row(
        'fix_time_and_tilt', mc.ac.to_numpy('float64'), 135.0,
        power, target_days, 'tilt set to metadata 31 degrees',
    ))

    # (d) Use observed air temperature and wind speed in the model.
    w_observed = w_slice.copy()
    w_observed['temp_air'] = (
        ori['lmd_temperature'].iloc[:192].to_numpy('float64')
    )
    w_observed['wind_speed'] = (
        ori['lmd_windspeed'].iloc[:192].to_numpy('float64')
    )
    mc.run_model(w_observed)
    rows.append(_variant_row(
        'fix_time_tilt_tempwind', mc.ac.to_numpy('float64'), 135.0,
        power, target_days,
        'metadata tilt + LMD air temperature/wind speed',
    ))

    # (e) McClear values are Wh/m2 per 15-min step (header says
    # integrated over the time step), so multiply by 4 for mean W/m2.
    w_units = w_observed.copy()
    w_units[['ghi', 'dni', 'dhi']] = (
        w_units[['ghi', 'dni', 'dhi']] * 4.0
    )
    mc.run_model(w_units)
    rows.append(_variant_row(
        'fix_units_stats_metadata_scale', mc.ac.to_numpy('float64'),
        40.0, power, target_days,
        'units 4x, then 40 arrays = 80000/(20*100); then MW /1e6',
    ))
    corrected_ac = mc.ac.to_numpy('float64') / 1e6 * 40.0
    corrected = pd.DataFrame({
        'valid_bjt': ori['date_time'].iloc[:192].astype(str).to_numpy(),
        'day': target_days.to_numpy(),
        'power_mw': power,
        'pv_clr_mw_corrected': corrected_ac,
        'kpv_corrected': np.where(
            corrected_ac > 1.0, power / corrected_ac, 0.0
        ),
    })
    corrected.to_csv(
        report / 'demo_corrected_timeseries.csv', index=False
    )

    audit = pd.DataFrame(rows)
    audit.to_csv(report / 'demo_variant_audit.csv', index=False)

    # The paper's Fig. 3 uses the 2019-03-06 S7 clear day. The official
    # read_weather() is hard-coded to 192 slots and cannot load the
    # 96-row 6-7 file, so build the correctly dated 96-row weather
    # frame here with the paper's original model settings (scale 135,
    # default T/W, orientation_strategy -> 36.644 deg).
    proc['valid_bjt'] = pd.to_datetime(proc['valid_bjt'])
    st = f"station{int(demo['station_id']):02d}"
    d6 = proc[
        (proc['station'] == st)
        & (proc['valid_bjt'] >= pd.Timestamp('2019-03-06 00:00'))
        & (proc['valid_bjt'] < pd.Timestamp('2019-03-07 00:00'))
    ].sort_values('valid_bjt').reset_index(drop=True)
    if len(d6) != 96:
        raise ValueError(f'march6 rows {len(d6)} != 96')
    s6 = pd.read_csv(
        paths['datasets'] / 'McClear' / 's7_clr_data_6-7.csv'
    )
    s6['date'] = pd.to_datetime(s6['date'], utc=True)
    w6 = pd.DataFrame({
        'ghi': s6['GHI'].to_numpy('float64'),
        'dni': s6['BNI'].to_numpy('float64'),
        'dhi': s6['DHI'].to_numpy('float64'),
    }, index=s6['date'])
    with contextlib.chdir(paths['src']):
        mc6 = kpv.init_PV_sys()
    mc6.run_model(w6)
    ac6 = np.asarray(mc6.ac, dtype='float64') / 1e6 * 135.0
    p6 = d6['power'].to_numpy('float64')
    days6 = d6['valid_bjt'].dt.strftime('%Y-%m-%d')
    stats6 = _day_stats(ac6, p6, days6)
    march6 = pd.DataFrame({
        'valid_bjt': d6['valid_bjt'].astype(str),
        'day': days6,
        'power_mw': p6,
        'pv_clr_mw': ac6,
        'kpv': np.where(ac6 > 1.0, p6 / ac6, 0.0),
    })
    march6.to_csv(
        report / 'demo_march6_original_style_timeseries.csv', index=False
    )
    (report / 'demo_march6_original_style_summary.json').write_text(
        json.dumps({
            'start_bjt': '2019-03-06 00:00',
            'end_bjt': '2019-03-07 00:00',
            'note': (
                'same original settings (scale135, default T/W, tilt '
                'from orientation_strategy=36.644) but correct dates; '
                'read_weather() was not used because it is hard-coded '
                'to 192 slots'
            ),
            'pv_clr_peak_mw': float(ac6.max()),
            'power_peak_mw': float(p6.max()),
            'days': stats6,
        }, ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8',
    )
    print('march6 original-style', stats6)

    metadata = pd.read_csv(
        paths['raw_data'] / 'metadata.csv', encoding='utf-8-sig'
    ).set_index('Station_ID')
    station = f"station{int(demo['station_id']):02d}"
    capacity_kw = float(metadata.loc[station, 'Capacity'])
    tilt_text = str(metadata.loc[station, 'Array_Tilt'])
    findings = {
        'author_demo_reproduced': True,
        'raw_rows_total': n_raw,
        'author_qc_rows_total': n_qc,
        'corrected_qc_e0n_fixed_z33': int(fixed_33.sum()),
        'corrected_qc_e0n_actual_zenith': int(fixed_sun.sum()),
        'metadata_station07_capacity_kw': capacity_kw,
        'metadata_station07_tilt': tilt_text,
        'metadata_station07_modules': int(
            metadata.loc[station, 'Panel_Number']
        ),
        'implied_array_count_20x100': (
            int(metadata.loc[station, 'Panel_Number']) / (20 * 100)
        ),
        'baseline_pv_clr_peak_mw': float(base_ac.max() / 1e6 * 135.0),
        'after_corrected_reconstruction_peak_mw': float(
            corrected_ac.max()
        ),
        'before_and_after_day_kpv_median': {
            'baseline': [float(v) for v in audit.loc[
                0, ['k_median_20190317', 'k_median_20190318']
            ]],
            'corrected': [
                float(_day_stats(corrected_ac, power, target_days)[0][
                    'kpv_median'
                ]),
                float(_day_stats(corrected_ac, power, target_days)[1][
                    'kpv_median'
                ]),
            ],
        },
        'McClear_first_date': str(full['date'].min()),
        'McClear_last_date': str(full['date'].max()),
        'note': (
            'The corrected reconstruction uses metadata-consistent tilt, '
            'units and inverter count; it is our reconstruction, not an '
            'author claim. All values are traced to the CSV files here.'
        ),
    }
    (report / 'demo_audit_summary.json').write_text(
        json.dumps(findings, ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8',
    )
    print(audit.round(3).to_string(index=False))
    print(qc_check.to_string(index=False))


if __name__ == '__main__':
    main()
