# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-24
# @author yinlb
"""AnEn field-paper baseline on the business_day_ahead protocol.

Single-station EDAC analog ensemble adapted from Zhang et al. (2019),
IEEE Transactions on Sustainable Energy 10(1):268-279,
doi:10.1109/TSTE.2018.2832634.  The fixed parameter set is the paper's
Table III EDAC/NAM column; no parameter is tuned on test folds.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'projects/pv_pvod_day_ahead/config.yaml'
DEFAULT_OUT = (
    ROOT / 'projects/pv_pvod_day_ahead/reports'
    / 'anen_business_day_ahead'
)
MODEL = 'anen'


def _pvc():
    path = ROOT / 'projects/pv_pvod_day_ahead/pvod_forecast.py'
    spec = importlib.util.spec_from_file_location('pvod_forecast', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _add_anen_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add the solar-time and declination inputs required by AnEn."""
    out = data.copy()
    utc = out['valid_bjt'] - pd.Timedelta(hours=8)
    minutes = (
        utc.dt.hour * 60.0
        + utc.dt.minute
        + utc.dt.second / 60.0
    ).to_numpy('float64')
    doy = (utc.dt.day_of_year + minutes / 1440.0).to_numpy('float64')
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    solar_min = (
        minutes + eqtime + 4.0 * out['longitude'].to_numpy('float64')
    )
    solar_hour = np.mod(solar_min / 60.0, 24.0)
    out['solar_hour'] = (
        np.floor(solar_hour + 0.5).astype('int64') % 24
    )
    doy_local = out['valid_bjt'].dt.day_of_year.to_numpy('float64')
    out['decl_deg'] = 23.5 * np.sin(
        np.deg2rad(360.0 / 365.0 * (doy_local - 81.0))
    )
    out['nwp_dhi'] = np.maximum(
        out['nwp_globalirrad'].to_numpy('float64')
        - out['nwp_directirrad'].to_numpy('float64')
        * out['cosz'].to_numpy('float64'),
        0.0,
    )
    return out


def _predict_targets(
    train: pd.DataFrame,
    test: pd.DataFrame,
    params: dict,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return AnEn predictions for one fold and per-row candidate counts."""
    tau = float(params['tau_delta_deg'])
    a_irr = float(params['a_irradiance'])
    a_temp = float(params['a_temperature'])
    n_analogs = int(params['n_analogs'])
    b1 = float(params['closest_weight'])
    if n_analogs < 2:
        raise ValueError('n_analogs must be at least 2')
    pred = np.full(len(test), np.nan, dtype='float64')
    n_candidates = np.zeros(len(test), dtype='int64')
    fallback = np.zeros(len(test), dtype='bool')
    t_hour = test['solar_hour'].to_numpy()
    t_ghi = test['nwp_globalirrad'].to_numpy('float64')
    t_dni = test['nwp_directirrad'].to_numpy('float64')
    t_dhi = test['nwp_dhi'].to_numpy('float64')
    t_temp = test['nwp_temperature'].to_numpy('float64')
    t_decl = test['decl_deg'].to_numpy('float64')
    for hour in np.unique(t_hour):
        cand = train.loc[train['solar_hour'] == hour]
        positions = np.flatnonzero(t_hour == hour)
        if cand.empty:
            fallback[positions] = True
            pred[positions] = float(train['y'].mean())
            continue
        c_ghi = cand['nwp_globalirrad'].to_numpy('float64')
        c_dni = cand['nwp_directirrad'].to_numpy('float64')
        c_dhi = cand['nwp_dhi'].to_numpy('float64')
        c_temp = cand['nwp_temperature'].to_numpy('float64')
        c_decl = cand['decl_deg'].to_numpy('float64')
        c_y = cand['y'].to_numpy('float64')
        for pos in positions:
            delta = np.abs(c_decl - t_decl[pos])
            eligible = (delta > 0.0) & (delta <= tau)
            n_eligible = int(eligible.sum())
            n_candidates[pos] = n_eligible
            if n_eligible == 0:
                idx = np.arange(len(cand))
                fallback[pos] = True
            else:
                idx = np.flatnonzero(eligible)
            cost = a_irr * (
                np.abs(t_ghi[pos] - c_ghi[idx])
                + np.abs(t_dni[pos] - c_dni[idx])
                + np.abs(t_dhi[pos] - c_dhi[idx])
            ) + a_temp * np.abs(t_temp[pos] - c_temp[idx])
            k = min(n_analogs, len(idx))
            order = np.argsort(cost, kind='stable')[:k]
            chosen = c_y[idx[order]]
            if k == 1:
                pred[pos] = chosen[0]
            else:
                pred[pos] = b1 * chosen[0] + (
                    (1.0 - b1) * float(chosen[1:].mean())
                )
    if not np.isfinite(pred).all():
        raise ValueError('AnEn produced non-finite predictions')
    info = pd.DataFrame({
        'n_candidates': n_candidates,
        'edac_fallback': fallback,
    })
    return pred, info


def _run_fold(
    data: pd.DataFrame,
    fold: pd.Series,
    params: dict,
) -> tuple[pd.DataFrame, dict]:
    """Predict one station-month fold and return its test rows."""
    station = fold['station']
    month = fold['month']
    group = data.loc[data['station'] == station]
    cut = pd.Timestamp(fold['train_cut_bjt'])
    train = group.loc[group['valid_bjt'] < cut].reset_index(drop=True)
    test = group.loc[group['month'] == month].reset_index(drop=True)
    if len(train) < 1000 or len(test) < 200:
        raise ValueError(f'empty fold {station} {month}')
    started = time.time()
    pred, cand_info = _predict_targets(train, test, params)
    if bool(params['clip_to_cap']):
        pred = np.clip(
            pred, 0.0, test['cap_mw'].to_numpy('float64')
        )
    out = test[[
        'station', 'valid_bjt', 'day', 'month', 'tod', 'y', 'cap_mw',
        'cosz', 'nwp_globalirrad',
    ]].copy()
    out['fold'] = fold['fold']
    out[MODEL] = pred
    info = {
        'fold': fold['fold'],
        'station': station,
        'month': month,
        'train_cut_bjt': str(cut),
        'n_train_rows': int(len(train)),
        'n_test_rows': int(len(test)),
        'n_test_days': int(test['day'].nunique()),
        'n_candidates_min': int(cand_info['n_candidates'].min()),
        'n_candidates_median': float(
            cand_info['n_candidates'].median()
        ),
        'n_candidates_max': int(cand_info['n_candidates'].max()),
        'n_edac_fallback': int(cand_info['edac_fallback'].sum()),
        'elapsed_sec': round(time.time() - started, 1),
    }
    return out, info


def _write_outputs(
    outdir: Path,
    res: pd.DataFrame,
    folds_out: pd.DataFrame,
    params: dict,
    pvc,
    n_boot: int,
    seed: int,
) -> None:
    """Write the small summary tables and the local prediction table."""
    outdir.mkdir(parents=True, exist_ok=True)
    res.to_parquet(outdir / 'predictions.parquet', index=False)
    folds_out.to_csv(outdir / 'fold_summary.csv', index=False)
    models = [MODEL] + [
        m for m in pvc.MODELS if m != MODEL and m in res.columns
    ]
    original = pvc.MODELS
    pvc.MODELS = models
    try:
        overall = pd.DataFrame([
            {'model': m, **pvc._basic_metrics(res, m)}
            for m in models
        ])
    finally:
        pvc.MODELS = original
    overall = overall.sort_values(
        'nrmse_cap_pct'
    ).reset_index(drop=True)
    overall.to_csv(outdir / 'metrics_overall.csv', index=False)
    by_station = _grouped(res, ['station'], models, pvc)
    by_month = _grouped(res, ['month'], models, pvc)
    by_fold = _grouped(res, ['fold'], models, pvc)
    by_station.to_csv(outdir / 'metrics_by_station.csv', index=False)
    by_month.to_csv(outdir / 'metrics_by_month.csv', index=False)
    by_fold.to_csv(outdir / 'metrics_by_fold.csv', index=False)
    bases = [m for m in ['lgbm_full', 'linear_sw_cosz', MODEL]
             if m in models]
    original = pvc.MODELS
    pvc.MODELS = models
    try:
        ci, contrast = pvc._bootstrap(
            res,
            n_boot,
            seed,
            bases=bases,
        )
    finally:
        pvc.MODELS = original
    ci['nrmse_point'] = ci['model'].map(
        overall.set_index('model')['nrmse_cap_pct']
    )
    ci.to_csv(outdir / 'bootstrap_nrmse.csv', index=False)
    contrast.to_csv(outdir / 'bootstrap_contrast.csv', index=False)
    summary = {
        'method': MODEL,
        'role': 'field_baseline',
        'paper': (
            'Zhang et al. (2019), A Solar Time Based Analog Ensemble'
            ' Method for Regional Solar Power Forecasting, IEEE TSTE'
            ' 10(1):268-279, doi:10.1109/TSTE.2018.2832634'
        ),
        'implementation': (
            'single-station EDAC, PVOD v5, business_day_ahead 87 folds;'
            ' fixed Table III EDAC/NAM parameters; no blending'
        ),
        'protocol': 'business_day_ahead',
        'parameters': params,
        'n_rows': int(len(res)),
        'n_folds': int(res['fold'].nunique()),
        'n_stations': int(res['station'].nunique()),
        'n_target_days': int(res['day'].nunique()),
        'deviation_notes': [
            'PVOD 15-min rows instead of original hourly resolution.',
            'Single-station EDAC only; no regional clustering and no '
            'multi-NWP blending.',
            'Original paper compares three NWP sources; PVOD supplies '
            'one WRF source, so the single-NWP EDAC/NAM column of '
            'Table III is used unchanged.',
            'The paper reports the single-site illustration with HDC; '
            'this adaptation fixes EDAC because the paper says EDAC may '
            'be more suitable for a single site.',
            'DHI derived from NWP GHI, DNI and cosz because PVOD does '
            'not provide a NWP DHI field.',
            'Original study period and rolling daily update are not '
            'used; the frozen 87-fold business_day_ahead protocol is '
            'used.',
            'Rows with no eligible EDAC candidate fall back to the same '
            'solar-hour training pool without the declination limit; '
            'counts are reported per fold.',
            'When fewer than five eligible candidates exist, all '
            'available candidates are used with the same closest weight '
            'and equal weights for the rest.',
            'Predictions are clipped to [0, cap_mw] to match the '
            'constraint used by all seven reference models; the paper '
            'does not state this clipping.',
        ],
    }
    (outdir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8',
    )
    print('\nOVERALL\n', overall.round(3).to_string(index=False))
    print('\nCONTRAST\n', contrast.round(3).to_string(index=False))


def _grouped(
    res: pd.DataFrame,
    keys: list[str],
    models: list[str],
    pvc,
) -> pd.DataFrame:
    """Reuse the primary grouping helper for the AnEn column."""
    original = pvc.MODELS
    pvc.MODELS = models
    try:
        return pvc._grouped_metrics(res, keys)
    finally:
        pvc.MODELS = original


def main() -> None:
    """Run the AnEn baseline over the frozen station-month folds."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit-folds', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    pvc = _pvc()
    cfg = pvc._load_config(args.config)
    params = cfg['anen']
    if (
        args.out_dir.exists()
        and any(args.out_dir.iterdir())
        and not args.overwrite
    ):
        parser.error(f'output directory is not empty: {args.out_dir}')
    data = _add_anen_features(pvc._load_data(cfg))
    folds = pvc._make_folds(
        data,
        cfg['protocol'],
        float(cfg['protocol']['business_embargo_hours']) / 24.0,
        0,
    )
    if args.limit_folds > 0:
        folds = folds.head(args.limit_folds).copy()
    print(
        f'AnEn folds={len(folds)} params={params}',
        flush=True,
    )
    parts = []
    info_rows = []
    for i, (_, fold) in enumerate(folds.iterrows(), start=1):
        part, info = _run_fold(data, fold, params)
        parts.append(part)
        info_rows.append(info)
        print(
            f'[{i}/{len(folds)}] {fold["fold"]} '
            f'train={info["n_train_rows"]} '
            f'test={info["n_test_rows"]} '
            f'cand_med={info["n_candidates_median"]:.0f} '
            f'fallback={info["n_edac_fallback"]} '
            f'time={info["elapsed_sec"]}s',
            flush=True,
        )
    new = pd.concat(parts, ignore_index=True)
    folds_out = pd.DataFrame(info_rows)
    if args.limit_folds == 0:
        base_path = pvc._prediction_path(cfg, 'business_day_ahead')
        base = pd.read_parquet(base_path)
        merged = base.merge(
            new[['station', 'valid_bjt', MODEL]],
            on=['station', 'valid_bjt'],
            how='left',
            validate='one_to_one',
        )
        if len(merged) != len(base) or merged[MODEL].isna().any():
            raise ValueError('full AnEn predictions do not cover baseline')
        if len(merged) != 105083:
            raise ValueError(f'unexpected primary frame size: {len(merged)}')
        res = merged
    else:
        res = new
    try:
        _write_outputs(
            args.out_dir,
            res,
            folds_out,
            params,
            pvc,
            int(cfg['protocol']['n_bootstrap']),
            int(cfg['protocol']['bootstrap_seed']),
        )
    except Exception as exc:
        print(f'write failed: {type(exc).__name__}: {exc}', flush=True)
        raise
    print(f'\nwrote {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
