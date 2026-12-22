# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-22
# @author yinlb
"""Add the reconstructed lead-time axis and stratified diagnostics.

Supplementary Note 2 of the 2026 Nature Communications PVOD follow-up
(10.1038/s41467-026-73817-3) says the daily WRF run is initialized from
the 12 UTC ECMWF forecast and uses the +28 h to +54 h window. PVOD
blocks start at 16:00 UTC and end at 15:45 UTC, so we reconstruct
lead = 28 + ((UTC hour - 16) mod 24): 28 to 51.75 h. The lead is a
reconstruction, not an issue timestamp in the release. Missing run tags
are skipped with a message, so running only the primary protocol is fine.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'
FORECAST_PATH = Path(__file__).with_name('pvod_forecast.py')
LEAD_BINS = [27.99, 36.0, 40.0, 44.0, 52.0]
LEAD_LABELS = ['28-36h', '36-40h', '40-44h', '44-52h']


def _load_forecast_module():
    """Load the sibling experiment module without changing sys.path."""
    spec = importlib.util.spec_from_file_location(
        'pvod_forecast', FORECAST_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError('cannot load pvod_forecast.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_config(path: Path) -> dict:
    """Load YAML and resolve all path entries against the repo root."""
    with Path(path).open(encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    for key, value in cfg['paths'].items():
        cfg['paths'][key] = (ROOT / value).resolve()
    return cfg


def _add_lead(res: pd.DataFrame) -> pd.DataFrame:
    """Add reconstructed lead in hours and a four-level bucket."""
    out = res.copy()
    utc = out['valid_bjt'] - pd.Timedelta(hours=8)
    hour = utc.dt.hour + utc.dt.minute / 60.0 + utc.dt.second / 3600.0
    out['lead_h'] = 28.0 + ((hour - 16.0) % 24.0)
    out['lead_bucket'] = pd.cut(
        out['lead_h'], bins=LEAD_BINS, labels=LEAD_LABELS,
    ).astype(str)
    return out


def _pred_path(cfg: dict, tag: str) -> Path:
    """Return prediction parquet path for a tag (matches forecast script)."""
    path = Path(cfg['paths']['predictions'])
    if tag != 'main':
        path = path.with_name(f'pvod_forecast_predictions_{tag}.parquet')
    return path


def _tag_inputs_exist(cfg: dict, tag: str) -> list[Path]:
    """Return list of missing input files for a tag (empty if complete)."""
    report_dir = Path(cfg['paths']['reports']) / tag
    required = [
        _pred_path(cfg, tag),
        report_dir / 'metrics_overall.csv',
        report_dir / 'bootstrap_nrmse.csv',
    ]
    return [p for p in required if not p.is_file()]


def _write_subset_sensitivity(
    pvc,
    lead_safe: pd.DataFrame,
    tag: str,
    sens: dict,
    cfg: dict,
    report: Path,
    valid_models: list[str],
) -> None:
    """Write station-subset and over-capacity sensitivity tables for a tag."""
    outlier = str(sens['outlier_station'])
    short = list(sens['short_stations'])
    subsets = {
        'all': lead_safe,
        'drop_outlier_station': lead_safe[
            lead_safe['station'] != outlier
        ],
        'drop_short_stations': lead_safe[
            ~lead_safe['station'].isin(short)
        ],
        'drop_outlier_and_short': lead_safe[
            (~lead_safe['station'].isin(short))
            & (lead_safe['station'] != outlier)
        ],
    }
    subset_rows = []
    for name, part in subsets.items():
        for model in valid_models:
            subset_rows.append({
                'subset': name,
                'model': model,
                'n_stations': int(part['station'].nunique()),
                'n_folds': int(part['fold'].nunique()),
                **pvc._basic_metrics(part, model),
            })
    pd.DataFrame(subset_rows).to_csv(
        report / f'valid_subset_overall_{tag}.csv', index=False
    )
    contrasts = {
        'lgbm_full minus linear_sw_cosz',
        'lgbm_phys minus linear_sw_cosz',
        'lgbm_swdown minus linear_swdown',
    }
    boot_rows = []
    for name, part in subsets.items():
        _, contrast = pvc._bootstrap(
            part, int(cfg['protocol']['n_bootstrap']),
            int(cfg['protocol']['bootstrap_seed']),
        )
        keep = contrast[contrast['contrast'].isin(contrasts)].copy()
        keep.insert(0, 'subset', name)
        boot_rows.append(keep)
    pd.concat(boot_rows, ignore_index=True).to_csv(
        report / f'valid_subset_bootstrap_{tag}.csv', index=False
    )
    over = lead_safe['y'] > lead_safe['cap_mw']
    clipped = lead_safe.copy()
    clipped['y'] = clipped['y'].clip(upper=clipped['cap_mw'])
    quality_rows = []
    for name, part in {
        'as_is': lead_safe,
        'drop_overcap_rows': lead_safe[~over],
        'clip_y_to_cap': clipped,
    }.items():
        for model in valid_models:
            quality_rows.append({
                'treatment': name,
                'model': model,
                **pvc._basic_metrics(part, model),
            })
    pd.DataFrame(quality_rows).to_csv(
        report / f'valid_overcap_handling_{tag}.csv', index=False
    )
    print(f'Subset and over-capacity sensitivity written for tag {tag}',
          flush=True)


def main() -> None:
    """Write lead distributions, stratified metrics and boundary checks."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        '--tags', default='',
        help='Comma-separated tags; default: config lead_analysis_tags',
    )
    args = parser.parse_args()
    cfg = _load_config(args.config)
    pvc = _load_forecast_module()
    valid_models = list(pvc.VALID_MODELS)
    default_tags = [
        str(t) for t in cfg['protocol']['lead_analysis_tags']
    ]
    tags = (
        [t.strip() for t in args.tags.split(',') if t.strip()]
        if args.tags else default_tags
    )
    report = Path(cfg['paths']['reports']) / 'lead_analysis'
    report.mkdir(parents=True, exist_ok=True)
    processed = pd.read_parquet(cfg['paths']['processed'])
    utc = processed['date_time_utc']
    all_lead = 28.0 + (
        (utc.dt.hour + utc.dt.minute / 60.0 - 16.0) % 24.0
    )
    print(
        'all-row reconstructed lead: min', float(all_lead.min()),
        'max', float(all_lead.max()),
        'count', int(all_lead.notna().sum()),
        flush=True,
    )

    # 1. Change-point check for the 16:00 UTC block boundary.
    rows = []
    for column in [
        'nwp_temperature',
        'nwp_windspeed',
        'nwp_globalirrad',
        'nwp_directirrad',
    ]:
        two = processed[['station', 'date_time_utc', column]].sort_values(
            ['station', 'date_time_utc']
        )
        two['diff'] = two.groupby('station')[column].diff().abs()
        two['gap'] = two.groupby('station')['date_time_utc'].diff()
        valid = two[two['gap'] == pd.Timedelta(minutes=15)]
        by_hour = valid.groupby(
            valid['date_time_utc'].dt.hour
        )['diff'].agg(['mean', 'size'])
        for hour, value in by_hour.iterrows():
            rows.append({
                'variable': column,
                'utc_hour': int(hour),
                'mean_abs_diff': float(value['mean']),
                'n': int(value['size']),
            })
    boundary = pd.DataFrame(rows)
    boundary.to_csv(report / 'lead_boundary_check.csv', index=False)

    # 2. Per-tag lead distribution, valid metrics and bootstrap contrasts.
    processed_tags = []
    for tag in tags:
        missing = _tag_inputs_exist(cfg, tag)
        if missing:
            print(
                f'Skip tag {tag}: missing {len(missing)} input file(s), '
                f'first missing: {missing[0]}. Run pvod_forecast.py for '
                'this tag first if you need it.',
                flush=True,
            )
            continue
        path = _pred_path(cfg, tag)
        res = _add_lead(pd.read_parquet(path))
        distribution = (
            res.groupby('lead_bucket', sort=True)
            .agg(n_rows=('y', 'size'), n_days=('day', 'nunique'),
                 n_stations=('station', 'nunique'))
            .reset_index()
        )
        distribution['tag'] = tag
        distribution.to_csv(
            report / f'lead_distribution_{tag}.csv', index=False
        )
        metrics = pvc._grouped_metrics(res, ['lead_bucket'])
        metrics.to_csv(
            report / f'metrics_by_lead_{tag}.csv', index=False
        )
        metrics[metrics['model'].isin(valid_models)].to_csv(
            report / f'valid_metrics_by_lead_{tag}.csv', index=False
        )
        report_dir = Path(cfg['paths']['reports']) / tag
        overall = pd.read_csv(report_dir / 'metrics_overall.csv')
        ci = pd.read_csv(report_dir / 'bootstrap_nrmse.csv')
        valid = overall[overall['model'].isin(valid_models)].merge(
            ci[['model', 'ci_low', 'ci_high']], on='model', how='left'
        )
        valid = valid[[
            'model', 'n', 'rmse_mw', 'nrmse_cap_pct', 'mae_mw',
            'bias_mw', 'r2', 'ci_low', 'ci_high',
        ]]
        valid.to_csv(report / f'valid_overall_{tag}.csv', index=False)
        contrast_parts = []
        for bucket, part in res.groupby('lead_bucket', sort=True):
            _, contrast = pvc._bootstrap(
                part, int(cfg['protocol']['n_bootstrap']),
                int(cfg['protocol']['bootstrap_seed']),
            )
            keep = contrast.copy()
            keep['lead_bucket'] = bucket
            contrast_parts.append(keep)
        contrast_out = pd.concat(contrast_parts, ignore_index=True)
        contrast_out['tag'] = tag
        contrast_out.to_csv(
            report / f'lead_bootstrap_contrast_{tag}.csv', index=False
        )
        processed_tags.append(tag)
        print('\n', tag, '\n', distribution.to_string(index=False),
              flush=True)
        wide = metrics.pivot(
            index='lead_bucket', columns='model',
            values='nrmse_cap_pct',
        )
        print(wide.round(2).to_string(), flush=True)

    # 3. Lead-safe sensitivity: subset and over-capacity handling per tag.
    sens = cfg['sensitivity']
    sens_tags = processed_tags if processed_tags else [
        str(t) for t in cfg['protocol']['lead_analysis_tags']
    ]
    for tag in sens_tags:
        path = _pred_path(cfg, tag)
        if not path.is_file():
            print(f'Skip subset sensitivity for {tag}: missing {path}',
                  flush=True)
            continue
        lead_safe = _add_lead(pd.read_parquet(path))
        _write_subset_sensitivity(
            pvc, lead_safe, tag, sens, cfg, report, valid_models
        )

    print('\nboundary hour 16 wind speed rank:')
    wind = boundary[boundary['variable'] == 'nwp_windspeed']
    top = wind.sort_values('mean_abs_diff', ascending=False).head(3)
    print(top.to_string(index=False))


if __name__ == '__main__':
    main()
