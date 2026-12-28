# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Updated re-run of the PVOD 2021 authors' Kpv case study.

Uses the same station07 dates, same module/inverter choices and the
same pvlib ModelChain, but fixes the issues found in the official demo:
correct UTC dates and McClear slice, metadata tilt 31 degrees, LMD
temperature/wind, Wh/m2-per-15-min -> W/m2 conversion, and the number
of arrays implied by the metadata (80000 / (20 * 100) = 40).
"""

from __future__ import annotations

import argparse
import json
import re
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


def _parse_tilt(text: str) -> float:
    """Parse e.g. 'South 31 deg' into the numeric tilt."""
    match = re.search(r'(\d+(?:\.\d+)?)', str(text))
    if match is None:
        raise ValueError(f'cannot parse tilt from {text!r}')
    return float(match.group(1))


def _parse_layout(text: str) -> tuple[int, int]:
    """Parse modules/string and strings/inverter from metadata."""
    mods = re.search(r'modules per string:\s*(\d+)', str(text))
    strings = re.search(r'strings per inverter:\s*(\d+)', str(text))
    if mods is None or strings is None:
        raise ValueError('cannot parse module layout')
    return int(mods.group(1)), int(strings.group(1))


def main() -> None:
    """Compute the corrected Kpv series, summary and diagnostic plots."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--start-bjt', default=None)
    parser.add_argument('--end-bjt', default=None)
    parser.add_argument('--out-prefix', default='demo_corrected')
    args = parser.parse_args()
    cfg = _load_config(args.config)
    paths = cfg['paths']
    report = paths['reports']
    report.mkdir(parents=True, exist_ok=True)

    # pvlib is imported only after PYTHONPATH has been set by the caller.
    from pvlib import location, pvsystem
    from pvlib.modelchain import ModelChain
    from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS

    metadata = pd.read_csv(
        paths['raw_data'] / 'metadata.csv', encoding='utf-8-sig'
    ).set_index('Station_ID')
    station = f"station{int(cfg['demo']['station_id']):02d}"
    row = metadata.loc[station]
    lat = float(row['Latitude'])
    lon = float(row['Longitude'])
    tilt = _parse_tilt(row['Array_Tilt'])
    mps, spi = _parse_layout(row['Layout'])
    panel_count = int(row['Panel_Number'])
    n_arrays = panel_count / (mps * spi)

    data = pd.read_parquet(paths['processed'])
    data['valid_bjt'] = pd.to_datetime(data['valid_bjt'])
    start_text = args.start_bjt or cfg['demo']['start_bjt']
    end_text = args.end_bjt or cfg['demo']['end_bjt']
    start = pd.Timestamp(start_text)
    end = pd.Timestamp(end_text)
    part = data[
        (data['station'] == station)
        & (data['valid_bjt'] >= start)
        & (data['valid_bjt'] < end)
    ].sort_values('valid_bjt').reset_index(drop=True)
    expected = int((end - start) / pd.Timedelta(minutes=15))
    if len(part) != expected:
        raise ValueError(f'expected {expected} rows, got {len(part)}')

    # Align McClear by its explicit UTC column. Use valid_bjt - 8 h as
    # the UTC target (the prepared table has timezone-naive BJT).
    utc_times = (
        part['valid_bjt'] - pd.Timedelta(hours=8)
    ).dt.tz_localize('UTC').reset_index(drop=True)
    full = pd.read_csv(paths['datasets'] / 'McClear' / 's7_clr_data.csv')
    full['date'] = pd.to_datetime(full['date'], utc=True)
    weather = full.set_index('date').reindex(utc_times)
    if weather['GHI'].isna().any():
        raise ValueError('missing McClear rows for target times')
    step_h = (
        utc_times.iloc[1] - utc_times.iloc[0]
    ).total_seconds() / 3600.0
    if step_h <= 0:
        raise ValueError('bad time step')
    # McClear file header: uom Wh m-2 integrated over the time step.
    weather = weather.rename(columns={
        'GHI': 'ghi', 'BNI': 'dni', 'DHI': 'dhi',
    })[['ghi', 'dni', 'dhi']] / step_h
    weather['temp_air'] = part['lmd_temperature'].to_numpy('float64')
    weather['wind_speed'] = part['lmd_windspeed'].to_numpy('float64')

    temp_params = TEMPERATURE_MODEL_PARAMETERS['sapm'][
        'open_rack_glass_glass'
    ]
    module = pvsystem.retrieve_sam('CECMod')[
        'Yingli_Energy__China__YL250P_29b'
    ]
    inverter = pvsystem.retrieve_sam('cecinverter')[
        'Advanced_Energy_Industries__Solaron_500kW__3159500_XXXX___480V_'
    ]
    inverter['Pdco'] = 567000.0
    inverter['Vdco'] = 315.0
    inverter['Vdcmax'] = 1000.0
    inverter['Idcmax'] = 1134.0
    inverter['Mppt_low'] = 460.0
    inverter['Mppt_high'] = 950.0
    system = pvsystem.PVSystem(
        surface_tilt=tilt,
        surface_azimuth=180.0,
        module_parameters=module,
        inverter_parameters=inverter,
        modules_per_string=mps,
        strings_per_inverter=spi,
        temperature_model_parameters=temp_params,
    )
    site = location.Location(lat, lon, tz='UTC')
    mc = ModelChain(
        system, site, transposition_model='perez',
        solar_position_method='nrel_numpy',
        aoi_model='physical', spectral_model='no_loss',
    )
    mc.run_model(weather)
    ac_mw = np.asarray(mc.ac, dtype='float64') / 1e6 * n_arrays
    power = part['power'].to_numpy('float64')
    out = pd.DataFrame({
        'valid_bjt': part['valid_bjt'].astype(str),
        'day': part['valid_bjt'].dt.strftime('%Y-%m-%d'),
        'power_mw': power,
        'pv_clr_mw_corrected': ac_mw,
        'kpv_corrected': np.where(ac_mw > 1.0, power / ac_mw, 0.0),
    })
    prefix = args.out_prefix
    out.to_csv(report / f'{prefix}_timeseries.csv', index=False)

    day_rows = []
    for day, group in out.groupby('day', sort=True):
        active = group[group['pv_clr_mw_corrected'] > 1.0]
        err = group['power_mw'] - group['pv_clr_mw_corrected']
        day_rows.append({
            'day': day,
            'n_rows': int(len(group)),
            'n_daylight': int(len(active)),
            'kpv_median': float(active['kpv_corrected'].median()),
            'kpv_mean': float(active['kpv_corrected'].mean()),
            'kpv_min': float(active['kpv_corrected'].min()),
            'kpv_max': float(active['kpv_corrected'].max()),
            'rmse_mw': float(np.sqrt(np.mean(err ** 2))),
            'mae_mw': float(np.mean(np.abs(err))),
        })
    summary = {
        'station': station,
        'start_bjt': start_text,
        'end_bjt': end_text,
        'rows': int(len(out)),
        'tilt_deg': tilt,
        'modules_per_string': mps,
        'strings_per_inverter': spi,
        'panel_count': panel_count,
        'n_arrays': n_arrays,
        'mcclear_step_hours': step_h,
        'pv_clr_peak_mw': float(ac_mw.max()),
        'power_peak_mw': float(power.max()),
        'days': day_rows,
    }
    (report / f'{prefix}_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8',
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(out['power_mw'], label='PV_MEAS')
    ax.plot(out['pv_clr_mw_corrected'], label='PV_CLR corrected')
    ax.set_ylabel('Power (MW)')
    ax.set_xlabel(f'15-min step, {start_text} to {end_text} BJT')
    ax.legend()
    fig.tight_layout()
    fig.savefig(report / f'{prefix}_clr.png', dpi=150)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False)[:1200])


if __name__ == '__main__':
    main()
