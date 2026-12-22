# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Audit the raw PVOD v5 station files and build one 15-minute cache.

The script records coverage, missing intervals, duplicates, capacity
consistency and value ranges, then adds the time and feature columns
used by the rolling experiment. The timestamp is converted from UTC to
Beijing time (UTC+8), as stated on the ScienceDB record page.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'

NWP_COLS = [
    'nwp_globalirrad',
    'nwp_directirrad',
    'nwp_temperature',
    'nwp_humidity',
    'nwp_windspeed',
    'nwp_winddirection',
    'nwp_pressure',
]
LMD_COLS = [
    'lmd_totalirrad',
    'lmd_diffuseirrad',
    'lmd_temperature',
    'lmd_pressure',
    'lmd_winddirection',
    'lmd_windspeed',
]
RAW_COLS = ['date_time', 'power'] + NWP_COLS + LMD_COLS


def _load_config(path: Path) -> dict:
    """Load YAML and resolve all path entries against the repo root."""
    with Path(path).open(encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    for key, value in cfg['paths'].items():
        cfg['paths'][key] = (ROOT / value).resolve()
    return cfg


def _solar_cosz(times_bjt: pd.Series, lat: float, lon: float) -> np.ndarray:
    """Return the NOAA approximation to the cosine of solar zenith."""
    utc = times_bjt - pd.Timedelta(hours=8)
    doy = (
        utc.dt.day_of_year
        + (utc.dt.hour + utc.dt.minute / 60.0) / 24.0
    ).to_numpy('float64')
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )
    utc_min = (
        utc.dt.hour * 60.0
        + utc.dt.minute
        + utc.dt.second / 60.0
    ).to_numpy('float64')
    hour_angle = np.deg2rad(
        (utc_min + eqtime + 4.0 * lon) / 4.0 - 180.0
    )
    latitude = np.deg2rad(lat)
    return (
        np.sin(latitude) * np.sin(decl)
        + np.cos(latitude) * np.cos(decl) * np.cos(hour_angle)
    )


def _missing_runs(
    times: pd.Series, station: str
) -> tuple[pd.DataFrame, int, int]:
    """Return missing-slot runs, slot count and longest gap in slots."""
    full = pd.date_range(times.min(), times.max(), freq='15min')
    missing = full.difference(pd.DatetimeIndex(times))
    if len(missing) == 0:
        return pd.DataFrame(), 0, 0
    series = pd.Series(missing)
    group = series.diff().ne(pd.Timedelta(minutes=15)).cumsum()
    rows = []
    for _, block in series.groupby(group):
        rows.append({
            'station': station,
            'start_utc': block.iloc[0],
            'end_utc': block.iloc[-1],
            'slots': int(len(block)),
            'hours': float(len(block) * 0.25),
        })
    return (
        pd.DataFrame(rows),
        int(len(missing)),
        int(series.groupby(group).size().max()),
    )


def _add_features(
    frame: pd.DataFrame,
    cosz_floor: float,
    offset_hours: int,
) -> pd.DataFrame:
    """Add the target, persistence and derived feature columns."""
    data = frame.copy()
    data['valid_bjt'] = data['date_time_utc'] + pd.Timedelta(
        hours=offset_hours
    )
    data['y'] = data['power'].clip(lower=0.0)
    data['cosz'] = _solar_cosz(
        data['valid_bjt'],
        float(data['latitude'].iloc[0]),
        float(data['longitude'].iloc[0]),
    )
    index = data.set_index('date_time_utc')['y']
    previous = index.reindex(
        data['date_time_utc'] - pd.Timedelta(hours=24)
    ).to_numpy('float64')
    data['persist'] = np.clip(previous, 0.0, None)

    cs_denom = 1361.0 * data['cosz'].clip(lower=cosz_floor)
    data['cs_index'] = (
        data['nwp_globalirrad'] / cs_denom
    ).clip(0.0, 1.2)
    data['temp_cell'] = (
        data['nwp_temperature'] + 0.025 * data['nwp_globalirrad']
    )
    data['hour'] = (
        data['valid_bjt'].dt.hour
        + data['valid_bjt'].dt.minute / 60.0
    )
    data['tod'] = (
        data['valid_bjt'].dt.hour * 4
        + data['valid_bjt'].dt.minute // 15
    )
    data['hour_sin'] = np.sin(2.0 * np.pi * data['hour'] / 24.0)
    data['hour_cos'] = np.cos(2.0 * np.pi * data['hour'] / 24.0)
    doy = data['valid_bjt'].dt.day_of_year.astype('float64')
    data['doy_sin'] = np.sin(2.0 * np.pi * doy / 365.25)
    data['doy_cos'] = np.cos(2.0 * np.pi * doy / 365.25)
    data['month'] = data['valid_bjt'].dt.strftime('%Y-%m')
    data['day'] = data['valid_bjt'].dt.normalize()
    return data


def main() -> None:
    """Run the audit and write the prepared table."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = _load_config(args.config)
    paths = cfg['paths']
    protocol = cfg['protocol']
    cosz_floor = float(
        np.cos(np.deg2rad(float(protocol['daytime_zenith_deg'])))
    )
    paths['reports'].mkdir(parents=True, exist_ok=True)
    paths['logs'].mkdir(parents=True, exist_ok=True)
    paths['processed'].parent.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        paths['metadata'], encoding='utf-8-sig'
    ).set_index('Station_ID')
    parts = []
    stats = []
    missing_frames = []
    duplicate_frames = []

    for station in sorted(meta.index):
        source = paths['raw_dir'] / f'{station}.csv'
        raw = pd.read_csv(source)
        if set(raw.columns) != set(RAW_COLS):
            raise ValueError(f'unexpected columns in {source}')
        raw['date_time'] = pd.to_datetime(raw['date_time'])
        raw = raw.sort_values('date_time', kind='mergesort')
        raw = raw.reset_index(drop=True)
        n_rows_raw = int(len(raw))
        duplicate_mask = raw['date_time'].duplicated(keep=False)
        duplicate_frames.append(
            raw.loc[duplicate_mask].assign(station=station)
        )
        n_duplicated = int(duplicate_mask.sum())
        # At station00 2019-01-01 01:15 UTC the first copy continues the
        # previous day's series and the second continues 1 January, so the
        # later row is kept. The stray record is documented in QC output.
        raw = raw.drop_duplicates('date_time', keep='last')
        raw = raw.reset_index(drop=True)
        raw.insert(0, 'station', station)
        raw = raw.rename(columns={'date_time': 'date_time_utc'})
        raw['cap_mw'] = float(meta.loc[station, 'Capacity']) / 1000.0
        raw['latitude'] = float(meta.loc[station, 'Latitude'])
        raw['longitude'] = float(meta.loc[station, 'Longitude'])
        missing, n_missing, longest_gap = _missing_runs(
            raw['date_time_utc'], station
        )
        if len(missing):
            missing_frames.append(missing)
        data = _add_features(raw, cosz_floor, int(
            protocol['utc_offset_hours']
        ))
        daytime = data['cosz'] > cosz_floor
        cap = float(data['cap_mw'].iloc[0])
        stats.append({
            'station': station,
            'capacity_mw': cap,
            'latitude': float(data['latitude'].iloc[0]),
            'longitude': float(data['longitude'].iloc[0]),
            'start_utc': data['date_time_utc'].min(),
            'end_utc': data['date_time_utc'].max(),
            'start_bjt': data['valid_bjt'].min(),
            'end_bjt': data['valid_bjt'].max(),
            'n_rows_raw': n_rows_raw,
            'n_duplicated_rows': n_duplicated,
            'n_removed_rows': n_rows_raw - int(len(data)),
            'n_rows': int(len(data)),
            'n_expected_slots': int(len(data) + n_missing),
            'n_missing_slots': n_missing,
            'missing_pct': round(
                100.0 * n_missing / (len(data) + n_missing), 2
            ),
            'longest_gap_hours': longest_gap * 0.25,
            'n_days': int(data['valid_bjt'].dt.normalize().nunique()),
            'daytime_rows': int(daytime.sum()),
            'power_min_mw': float(data['power'].min()),
            'power_max_mw': float(data['power'].max()),
            'power_over_cap_pct': round(
                100.0 * float((data['power'] > cap).mean()), 2
            ),
            'power_negative_pct': round(
                100.0 * float((data['power'] < 0.0).mean()), 2
            ),
            'lmd_totalirrad_max': float(data['lmd_totalirrad'].max()),
            'lmd_totalirrad_gt1400': int(
                (data['lmd_totalirrad'] > 1400.0).sum()
            ),
            'lmd_diffuse_gt_total_pct': round(
                100.0 * float(
                    (data['lmd_diffuseirrad'] > data['lmd_totalirrad'])
                    .mean()
                ), 2
            ),
            'nwp_globalirrad_max': float(
                data['nwp_globalirrad'].max()
            ),
            'nwp_directirrad_le_global_pct': round(
                100.0 * float(
                    (data['nwp_directirrad'] <= data['nwp_globalirrad'])
                    .mean()
                ), 2
            ),
        })
        parts.append(data)
        print(
            station, 'rows', len(data), 'daytime', int(daytime.sum()),
            'missing', n_missing, 'overcap',
            f'{100 * float((data["power"] > cap).mean()):.2f}%',
            flush=True,
        )

    prepared = pd.concat(parts, ignore_index=True)
    prepared.to_parquet(paths['processed'], index=False)
    summary = pd.DataFrame(stats)
    summary.to_csv(paths['reports'] / 'data_summary.csv', index=False)
    if missing_frames:
        pd.concat(missing_frames, ignore_index=True).to_csv(
            paths['reports'] / 'missing_intervals.csv', index=False
        )
    if duplicate_frames:
        pd.concat(duplicate_frames, ignore_index=True).to_csv(
            paths['reports'] / 'duplicate_rows.csv', index=False
        )
    print('\nSTATION SUMMARY\n', summary.to_string(index=False))
    print('\nprepared rows:', len(prepared), flush=True)


if __name__ == '__main__':
    main()
