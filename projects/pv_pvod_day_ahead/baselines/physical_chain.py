# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-24
# @author yinlb
"""Adapted physical PV model-chain baseline for the PVOD case.

This is a deliberately simplified PVOD adapter motivated by the physical
model chains compared by Mayer & Gróf (2021), Applied Energy 283:116239.
It is not a full reproduction of their 32,400-chain comparison: PVOD
supplies NWP GHI and DNI, so the DHI closure replaces a separation model,
and the metadata lack the row geometry needed for beam shading.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'projects/pv_pvod_day_ahead/config.yaml'
DEFAULT_OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'physical_business_day_ahead'
)
MODEL = 'physical'


def _pvc():
    path = ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py'
    spec = importlib.util.spec_from_file_location('pvod_forecast', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tilt_lookup(meta_path: Path) -> dict[str, float]:
    """Return station tilt in degrees parsed from the metadata table."""
    meta = pd.read_csv(meta_path)
    vals = meta['Array_Tilt'].str.extract(r'([0-9]+(?:\.[0-9]+)?)')[0]
    if vals.isna().any():
        raise ValueError('unparsed Array_Tilt')
    return {
        str(station): float(val)
        for station, val in zip(meta['Station_ID'], vals)
    }


def _solar_geometry(
    data: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return zenith, azimuth from north, and declination in radians."""
    utc = data['valid_bjt'] - pd.Timedelta(hours=8)
    minutes = (
        utc.dt.hour * 60.0
        + utc.dt.minute
        + utc.dt.second / 60.0
    ).to_numpy('float64')
    doy = (utc.dt.day_of_year + minutes / 1440.0).to_numpy('float64')
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0)
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    lon = data['longitude'].to_numpy('float64')
    lat = np.deg2rad(data['latitude'].to_numpy('float64'))
    hour_angle = np.deg2rad(
        (minutes + eqtime + 4.0 * lon) / 4.0 - 180.0
    )
    cosz = data['cosz'].to_numpy('float64')
    sinz = np.sqrt(np.maximum(1.0 - cosz * cosz, 0.0))
    valid = sinz > 0.0
    sin_az = np.zeros(len(data), dtype='float64')
    cos_az = np.zeros(len(data), dtype='float64')
    sin_az[valid] = (
        -np.cos(decl[valid]) * np.sin(hour_angle[valid]) / sinz[valid]
    )
    cos_az[valid] = (
        np.sin(decl[valid]) - np.sin(lat[valid]) * cosz[valid]
    ) / (np.cos(lat[valid]) * sinz[valid])
    az = np.arctan2(sin_az, cos_az)
    return np.arccos(np.clip(cosz, -1.0, 1.0)), az, decl


def _iam_physical(
    aoi_deg: np.ndarray,
    n: float,
    k_ext: float,
    thickness: float,
) -> np.ndarray:
    """Physical incidence-angle modifier (Marion 2017 parameters)."""
    aoi = np.where(aoi_deg <= 0.0, 1e-6, aoi_deg)
    a = np.deg2rad(np.minimum(aoi, 90.0))
    theta_r = np.arcsin(np.sin(a) / n)
    rho_zero = ((1.0 - n) / (1.0 + n)) ** 2
    tau_zero = np.exp(-k_ext * thickness)
    rho_para = (
        np.tan(theta_r - a) / np.tan(theta_r + a)
    ) ** 2
    rho_perp = (
        np.sin(theta_r - a) / np.sin(theta_r + a)
    ) ** 2
    tau = np.exp(-k_ext * thickness / np.cos(theta_r))
    iam = (1.0 - (rho_para + rho_perp) / 2.0) / (
        1.0 - rho_zero
    ) * tau / tau_zero
    iam = np.clip(iam, 0.0, None)
    iam = np.where(np.abs(aoi_deg) < 1e-6, 1.0, iam)
    return np.where(aoi_deg > 90.0, 0.0, iam)


def _predict(
    data: pd.DataFrame,
    tilts: dict[str, float],
    params: dict,
) -> np.ndarray:
    """Compute one physical-chain power prediction per PVOD row."""
    z, az, _decl = _solar_geometry(data)
    cosz = np.cos(z)
    sinz = np.sin(z)
    tilt = data['station'].map(tilts).to_numpy('float64')
    if not np.isfinite(tilt).all():
        raise ValueError('missing tilt for some stations')
    beta = np.deg2rad(tilt)
    surface_az = np.deg2rad(float(params['surface_azimuth_deg']))
    cos_aoi = (
        np.cos(beta) * cosz
        + np.sin(beta) * sinz * np.cos(az - surface_az)
    )
    cos_aoi = np.clip(cos_aoi, -1.0, 1.0)
    aoi_deg = np.rad2deg(np.arccos(cos_aoi))
    iam = _iam_physical(
        aoi_deg,
        float(params['iam_n']),
        float(params['iam_k']),
        float(params['iam_l']),
    )
    ghi = data['nwp_globalirrad'].to_numpy('float64')
    dni = data['nwp_directirrad'].to_numpy('float64')
    dhi = np.maximum(ghi - dni * cosz, 0.0)
    poa_beam = dni * np.maximum(cos_aoi, 0.0) * iam
    poa_sky = dhi * (1.0 + np.cos(beta)) / 2.0
    poa_ground = (
        ghi * float(params['albedo']) * (1.0 - np.cos(beta)) / 2.0
    )
    poa = poa_beam + poa_sky + poa_ground
    temp_air = data['nwp_temperature'].to_numpy('float64')
    tcell = temp_air + (
        float(params['noct_c']) - 20.0
    ) / 800.0 * poa
    cap = data['cap_mw'].to_numpy('float64')
    pdc = (
        cap
        * poa / 1000.0
        * (1.0 + float(params['gamma_pdc']) * (tcell - 25.0))
    )
    pac = float(params['inverter_efficiency']) * pdc
    if bool(params['clip_to_cap']):
        pac = np.clip(pac, 0.0, cap)
    else:
        pac = np.clip(pac, 0.0, None)
    return pac


def _metrics_table(res: pd.DataFrame, models: list[str], pvc) -> pd.DataFrame:
    """Compute overall, monthly and station metrics using primary helpers."""
    original = pvc.MODELS
    pvc.MODELS = models
    try:
        rows = [
            {'model': model, **pvc._basic_metrics(res, model)}
            for model in models
        ]
        overall = pd.DataFrame(rows).sort_values('nrmse_cap_pct')
        by_station = pvc._grouped_metrics(res, ['station'])
        by_month = pvc._grouped_metrics(res, ['month'])
        by_fold = pvc._grouped_metrics(res, ['fold'])
    finally:
        pvc.MODELS = original
    return overall.reset_index(drop=True), by_station, by_month, by_fold


def main() -> None:
    """Compute and write the adapted physical-chain baseline."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if (
        args.out_dir.exists()
        and any(args.out_dir.iterdir())
        and not args.overwrite
    ):
        parser.error(f'output directory is not empty: {args.out_dir}')
    pvc = _pvc()
    cfg = pvc._load_config(args.config)
    params = cfg['physical_chain']
    data = pvc._load_data(cfg)
    print(f'physical-chain rows={len(data)}', flush=True)
    tilts = _tilt_lookup(Path(cfg['paths']['metadata']))
    data = data.copy()
    data[MODEL] = _predict(data, tilts, params)
    base = pd.read_parquet(
        pvc._prediction_path(cfg, 'business_day_ahead')
    )
    merged = base.merge(
        data[['station', 'valid_bjt', MODEL]],
        on=['station', 'valid_bjt'],
        how='left',
        validate='one_to_one',
    )
    if len(merged) != 105083 or merged[MODEL].isna().any():
        raise ValueError('physical predictions do not cover primary frame')
    overall, by_station, by_month, by_fold = _metrics_table(
        merged, [MODEL] + list(pvc.MODELS), pvc
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(args.out_dir / 'predictions.parquet', index=False)
    overall.to_csv(args.out_dir / 'metrics_overall.csv', index=False)
    by_station.to_csv(args.out_dir / 'metrics_by_station.csv', index=False)
    by_month.to_csv(args.out_dir / 'metrics_by_month.csv', index=False)
    by_fold.to_csv(args.out_dir / 'metrics_by_fold.csv', index=False)
    original = pvc.MODELS
    pvc.MODELS = [MODEL] + original
    try:
        ci, contrast = pvc._bootstrap(
            merged,
            int(cfg['protocol']['n_bootstrap']),
            int(cfg['protocol']['bootstrap_seed']),
            bases=['lgbm_full', 'linear_sw_cosz', MODEL],
        )
    finally:
        pvc.MODELS = original
    ci['nrmse_point'] = ci['model'].map(
        overall.set_index('model')['nrmse_cap_pct']
    )
    ci.to_csv(args.out_dir / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(args.out_dir / 'bootstrap_contrast.csv', index=False)
    summary = {
        'method': MODEL,
        'role': 'adapted_physical_baseline',
        'paper': (
            'Mayer & Gróf (2021), Extensive comparison of physical '
            'models for photovoltaic power forecasting, Applied Energy'
            ' 283:116239, doi:10.1016/j.apenergy.2020.116239'
        ),
        'implementation': (
            'Adapted physical chain on PVOD v5 business_day_ahead rows: '
            'NWP DNI+GHi closure, Liu-Jordan isotropic POA, physical '
            'IAM, NOCT cell temperature, linear PV module model and '
            'constant inverter efficiency.'
        ),
        'parameters': params,
        'n_rows': int(len(merged)),
        'n_folds': int(merged['fold'].nunique()),
        'n_stations': int(merged['station'].nunique()),
        'n_target_days': int(merged['day'].nunique()),
        'deviation_notes': [
            'Not a full Mayer & Gróf reproduction: their 32,400-chain '
            'comparison and BRL separation model are not rerun here. '
            'PVOD NWP supplies both GHI and DNI, so DHI is closure-'
            'derived and no separation model is applied.',
            'No beam-shading calculation: PVOD metadata do not contain '
            'the row geometry needed for the paper beam-shading model.',
            'Physical IAM uses the pvlib Marion-2017 physical form '
            'with n=1.526, K=4, L=0.002, applied to the beam component '
            'only; diffuse components receive no IAM correction.',
            'NOCT=45 C, gamma_pdc=-0.004 / C and inverter efficiency '
            '0.96 are fixed assumptions; PVOD has no module datasheet '
            'values for these parameters.',
            'No calibration/training is done on PVOD power; predictions '
            'use only the target-day NWP fields and station metadata.',
            'Predictions are clipped to [0, cap_mw].',
        ],
    }
    (args.out_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8',
    )
    print(overall.round(3).to_string(index=False), flush=True)
    print(f'wrote {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
