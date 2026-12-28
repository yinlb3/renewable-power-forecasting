# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-24
# @author yinlb
"""Profile downloaded public datasets and estimate runtimes (no experiments).

This script performs descriptive data profiling only: file/column schemas,
row counts, date spans, sampling intervals, missingness and unit checks, plus
analytical runtime projections anchored on measured PVOD timings. It never
fits or evaluates a forecasting model on any external dataset.
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
import urllib.parse
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'projects/pv_pvod_day_ahead/data/public_datasets'
OUT_DIR = ROOT / 'projects/pv_pvod_day_ahead/reports/dataset_analysis'
S3_OEDI = 'https://oedi-data-lake.s3.amazonaws.com'
S3_NS = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}


def _safe_write_member(zf: zipfile.ZipFile, member: str, dest: Path,
                       total_cap: list[int]) -> Path | None:
    """Extract one archive member safely without overwriting files."""
    info = zf.getinfo(member)
    if info.is_dir():
        return None
    if info.file_size > 200 * 1024 * 1024:
        return None
    if total_cap[0] + info.file_size > 700 * 1024 * 1024:
        return None
    rel = Path(member)
    if rel.is_absolute() or '..' in rel.parts:
        return None
    tgt = dest / rel
    tgt.parent.mkdir(parents=True, exist_ok=True)
    if tgt.exists():
        return tgt
    payload = zf.read(info)
    tgt.write_bytes(payload)
    total_cap[0] += info.file_size
    return tgt


def _df_summary(df: pd.DataFrame, max_cols: int = 40) -> dict:
    """Return concise schema and numeric summary for a dataframe."""
    cols = []
    for c in list(df.columns)[:max_cols]:
        s = df[c]
        rec = {'name': str(c), 'dtype': str(s.dtype),
               'na_pct': round(float(s.isna().mean() * 100), 3)}
        if pd.api.types.is_numeric_dtype(s):
            cl = s.dropna()
            if len(cl):
                rec.update({
                    'min': float(cl.min()),
                    'median': float(cl.median()),
                    'max': float(cl.max()),
                })
        cols.append(rec)
    return {'shape': [int(df.shape[0]), int(df.shape[1])],
            'n_cols_total': int(df.shape[1]), 'columns': cols}


def _time_profile(s: pd.Series, utc: bool = False) -> dict:
    """Profile timestamps: span, sampling interval and duplicate share."""
    t = pd.to_datetime(s, format='mixed', errors='coerce', utc=utc)
    ok = t.dropna().sort_values()
    uniq = ok.drop_duplicates()
    diffs = uniq.diff().dropna()
    mode_td = None
    if len(diffs):
        mode_td = str(diffs.mode().iloc[0])
    return {
        'min': str(t.min()), 'max': str(t.max()),
        'na_count': int(t.isna().sum()),
        'n_unique': int(uniq.nunique()),
        'median_step': mode_td,
        'duplicate_row_share_pct': round(
            float(1.0 - uniq.nunique() / max(len(t.dropna()), 1)) * 100, 2
        ),
    }


def _profile_fets() -> dict:
    """Profile FETS archive categories and PV targets + NWP/ERA5 covariates."""
    zpath = DATA / 'fets' / 'FETS_Dataset.zip'
    out = {'zip_bytes': zpath.stat().st_size}
    with zipfile.ZipFile(zpath) as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        ov_name = next(
            n for n in names if n.endswith('zenodo_dataset_overview.csv')
        )
        prefix = ov_name[:-len('zenodo_dataset_overview.csv')]
        # Top-level category sizes under common root prefix
        cats = {}
        for info in zf.infolist():
            if info.filename.startswith(prefix) and not info.is_dir():
                rel = info.filename[len(prefix):]
                top = rel.split('/')[0] if '/' in rel else '_root_files'
                rec = cats.setdefault(top, {'files': 0, 'mb': 0.0})
                rec['files'] += 1
                rec['mb'] = round(rec['mb'] + info.file_size / 1e6, 2)
        out['categories'] = cats
        ov_bytes = zf.read(ov_name)
        ov = pd.read_csv(io.BytesIO(ov_bytes))
        out['overview_shape'] = list(ov.shape)
        out['overview_columns'] = [str(c) for c in ov.columns]
        (DATA / 'fets').mkdir(parents=True, exist_ok=True)
        ov_p = DATA / 'fets' / 'overview_extracted.csv'
        if not ov_p.exists():
            ov_p.write_bytes(ov_bytes)
        # Save html description for local reference (data/ is git-ignored)
        for n in names:
            if n.endswith('zenodo_description.html'):
                hp = DATA / 'fets' / 'zenodo_description.html'
                if not hp.exists():
                    hp.write_bytes(zf.read(n))

        # Identify PV-related dataset directories from overview paths or names
        ov_text = ov.astype(str).apply(
            lambda col: col.str.contains('solar|photovoltaic|pv_', case=False,
                                        regex=True)
        ).any(axis=1)
        pv_rows = ov[ov_text]
        out['overview_solar_like_rows'] = pv_rows.head(20).to_dict('records')

        # Find target files (non-covariate parquet) whose path mentions solar/pv
        # under Non-Dispatchable Generation category
        pv_dirs = set()
        for n in names:
            rel = n[len(prefix):] if n.startswith(prefix) else n
            low = rel.lower()
            if 'non-dispatchable' in low and '/covariates/' not in low:
                parts = rel.split('/')
                if len(parts) >= 3:
                    dname = '/'.join(parts[:-1])
                    if any(k in low for k in ['solar', 'pv', 'photovolt']):
                        pv_dirs.add(dname)
        out['pv_target_dirs'] = sorted(pv_dirs)

        # Profile up to 4 PV target series directories
        extract_dir = DATA / 'fets' / 'extracted_pv'
        cap = [0]
        target_profiles = []
        chosen_dirs = sorted(pv_dirs)[:4]
        for dname in chosen_dirs:
            t_members = [
                prefix + dname + '/' + n.split('/')[-1] for n in names
                if n.startswith(prefix + dname + '/')
                and '/covariates/' not in n
                and n.endswith('.parquet')
            ]
            c_members = [
                n for n in names
                if n.startswith(prefix + dname + '/covariates/')
                and n.endswith('.parquet')
            ]
            dir_rec = {'dir': dname, 'target_files': [], 'covariate_files': []}
            for tm in t_members[:1]:
                info = zf.getinfo(tm)
                if info.file_size < 300 * 1024 * 1024:
                    df = pd.read_parquet(io.BytesIO(zf.read(info)))
                    tr = {'member': tm, **_df_summary(df)}
                    for c in df.columns:
                        if 'time' in str(c).lower() or str(c).lower() == 'ds':
                            tr['time'] = _time_profile(df[c])
                            break
                    target_profiles_path = _safe_write_member(
                        zf, tm, extract_dir, cap
                    )
                    tr['local_extract'] = (
                        str(target_profiles_path)
                        if target_profiles_path else None
                    )
                    dir_rec['target_files'].append(tr)
            for cm in c_members:
                cinfo = zf.getinfo(cm)
                crec = {'member': cm,
                        'uncompressed_mb': round(cinfo.file_size / 1e6, 2)}
                if cinfo.file_size < 200 * 1024 * 1024:
                    cdf = pd.read_parquet(io.BytesIO(zf.read(cinfo)))
                    crec.update(_df_summary(cdf, max_cols=50))
                    tcols = [
                        str(c) for c in cdf.columns
                        if any(k in str(c).lower() for k in
                               ['time', 'date', 'step', 'lead', 'run', 'init'])
                    ]
                    crec['time_like_columns'] = tcols
                dir_rec['covariate_files'].append(crec)
            target_profiles.append(dir_rec)
        out['pv_profiles'] = target_profiles
    return out


def _profile_energyts() -> dict:
    """Profile EnergyTS archive PV subsets and covariate descriptions."""
    zpath = DATA / 'energyts' / 'EnergyEVA_Timeseries_Dataset.zip'
    out = {'zip_bytes': zpath.stat().st_size}
    with zipfile.ZipFile(zpath) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        names = [i.filename for i in infos]
        out['n_files_total'] = len(names)
        # Print two-level grouping summary
        groups = {}
        for info in infos:
            parts = Path(info.filename).parts
            key = '/'.join(parts[:2]) if len(parts) >= 2 else parts[0]
            rec = groups.setdefault(key, {'files': 0, 'mb': 0.0})
            rec['files'] += 1
            rec['mb'] = round(rec['mb'] + info.file_size / 1e6, 2)
        out['groups'] = groups
        out['readme_or_doc_files'] = [
            n for n in names
            if any(k in Path(n).name.lower()
                   for k in ['readme', 'description', '.md'])
        ][:20]
        docs = {}
        for n in out['readme_or_doc_files'][:5]:
            if zf.getinfo(n).file_size < 1_000_000:
                txt = zf.read(n).decode('utf-8', errors='replace')
                docs[n] = txt[:5000]
        out['docs_excerpt'] = docs

        pv_files = [
            n for n in names
            if any(k in n.lower() for k in ['solar', 'pv', 'photovoltaic'])
            and n.endswith(('.csv', '.parquet'))
        ]
        out['pv_file_members'] = [
            {'member': n, 'mb': round(zf.getinfo(n).file_size / 1e6, 2)}
            for n in pv_files
        ]
        # Profile up to 6 PV files and extract them locally (cap handled)
        extract_dir = DATA / 'energyts' / 'extracted_pv'
        cap = [0]
        profs = []
        for n in pv_files[:6]:
            info = zf.getinfo(n)
            if info.file_size > 300 * 1024 * 1024:
                profs.append({'member': n, 'skipped': 'too_large_for_memory'})
                continue
            if n.endswith('.csv'):
                df = pd.read_csv(io.BytesIO(zf.read(n)))
            else:
                df = pd.read_parquet(io.BytesIO(zf.read(n)))
            rec = {'member': n, **_df_summary(df)}
            for c in df.columns:
                cs = str(c).lower()
                if (any(k in cs for k in ['date', 'time', 'ds'])
                        or c == df.index.name):
                    tp = _time_profile(df[c])
                    if tp['na_count'] < len(df) * 0.5:
                        rec['time'] = tp
                        rec['time_column'] = str(c)
                        break
            p = _safe_write_member(zf, n, extract_dir, cap)
            rec['local_extract'] = str(p) if p else None
            profs.append(rec)
        out['pv_profiles'] = profs
    return out


def _profile_gefcom() -> dict:
    """Profile GEFCom2014-S stitched targets and NWP predictor tables."""
    zp = DATA / 'gefcom2014' / 'gefcom2014_mmc1.zip'
    out = {'zip_bytes': zp.stat().st_size}
    with zipfile.ZipFile(zp) as z:
        s_bytes = z.read('GEFCom2014 Data/GEFCom2014-S_V2.zip')
    with zipfile.ZipFile(io.BytesIO(s_bytes)) as sz:
        names = sz.namelist()
        train_frames = []
        for k in range(1, 16):
            m = [n for n in names if n.endswith(f'/train{k}.csv')]
            if m:
                train_frames.append(pd.read_csv(sz.open(m[0])))
        sol = [
            n for n in names
            if 'Solution to Task 15' in n and n.endswith('.csv')
        ]
        if sol:
            train_frames.append(pd.read_csv(sz.open(sol[0])))
        all_tr = pd.concat(train_frames, ignore_index=True)
        all_tr = all_tr.drop_duplicates(['ZONEID', 'TIMESTAMP'])
        all_tr['t'] = pd.to_datetime(all_tr['TIMESTAMP'], format='%Y%m%d %H:%M')
        per_zone = {}
        for zid, g in all_tr.groupby('ZONEID'):
            tp = _time_profile(g['t'])
            tp['n_rows'] = int(len(g))
            tp['power_min'] = float(g['POWER'].min())
            tp['power_mean'] = float(g['POWER'].mean())
            tp['power_max'] = float(g['POWER'].max())
            tp['power_na'] = int(g['POWER'].isna().sum())
            per_zone[str(zid)] = tp
        out['zones'] = per_zone
        out['unique_target_rows_total'] = int(len(all_tr))
        out['n_tasks'] = 15

        # Predictors coverage and unit scale check
        p1 = [n for n in names if n.endswith('/predictors1.csv')][0]
        df1 = pd.read_csv(sz.open(p1))
        out['predictors1'] = _df_summary(df1)
        v = df1.sort_values(['ZONEID', 'TIMESTAMP'])['VAR169']
        sdf = df1.sort_values(['ZONEID', 'TIMESTAMP'])
        diffs = v.groupby(sdf['ZONEID']).diff()
        out['var169_ssrd_diff'] = {
            'share_positive_pct': round(float((diffs > 0).mean() * 100), 2),
            'share_negative_pct': round(float((diffs < 0).mean() * 100), 2),
            'min': float(v.min()), 'max': float(v.max()),
        }
        # Check benchmark file is quantiles not truth
        bm = [n for n in names if n.endswith('/benchmark1.csv')]
        if not bm:
            bm = [n for n in names if 'benchmark1.csv' in n.lower()]
        if bm:
            b = pd.read_csv(sz.open(bm[0]), nrows=5)
            out['benchmark1_columns_sample'] = [str(c) for c in b.columns[:10]]
    return out


def _fetch_s3_file(url: str, target: Path) -> bool:
    """Download a small S3 file if missing; skip 404s without retrying."""
    if target.exists():
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={'User-Agent': 'python-urllib/3.13'}
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            payload = r.read()
    except urllib.error.HTTPError as exc:
        print(f'Skip S3 file HTTP {exc.code}: {url}', flush=True)
        return False
    target.write_bytes(payload)
    return True


def _profile_pvdaq() -> dict:
    """Profile PVDAQ metadata, sentinels, calc_scale and MW 2022 sample."""
    base = DATA / 'pvdaq'
    out = {}
    sysm = pd.read_csv(base / 'systems_20250729.csv', low_memory=False)
    cap = pd.to_numeric(sysm['dc_capacity_kW'], errors='coerce')
    sz = pd.to_numeric(sysm['dataset_size_mb'], errors='coerce')
    out['systems_csv'] = {
        'rows': int(len(sysm)),
        'unique_system_ids': int(sysm['system_id'].nunique()),
        'qa_status_counts': sysm['qa_status'].value_counts().to_dict(),
        'dc_capacity_kw_quantiles': {
            k: float(v) for k, v in cap.quantile([0.25, 0.5, 0.75]).items()
        },
        'n_systems_cap_ge_1mw': int((cap >= 1000).sum()),
        'n_systems_2_channels': int(
            (sysm['available_sensor_channels'] == 2).sum()
        ),
        'channels_median': float(sysm['available_sensor_channels'].median()),
        'dataset_size_mb_sum_tb': round(float(sz.sum() / 1e6), 3),
        'top_timezones': sysm['timezone_or_utc_offset'].value_counts(
        ).head(8).to_dict(),
    }

    # System 10 long parquet sample
    files = sorted(base.glob('system_10__*.parquet'))
    d10 = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    m10 = pd.read_parquet(base / 'metrics_system10.parquet')
    units10 = m10.set_index('metric_id')['units'].to_dict()
    ac = d10.loc[d10['metric_id'] == 423, 'value']
    poa = d10.loc[d10['metric_id'] == 421, 'value']
    t10 = pd.to_datetime(d10['measured_on'], errors='coerce')
    t10_sys = sysm.loc[sysm['system_id'] == 10].iloc[0]
    out['sample_system10_long'] = {
        'dc_capacity_kw': float(t10_sys['dc_capacity_kW']),
        'timezone': str(t10_sys['timezone_or_utc_offset']),
        'rows_long': int(len(d10)),
        'n_days_files': int(len(files)),
        'time': _time_profile(d10['measured_on']),
        'utc_measured_on_nonnull_pct': round(
            float(d10['utc_measured_on'].notna().mean() * 100), 2
        ),
        'sentinel_lt_neg10000_count': int((d10['value'] <= -10000).sum()),
        'ac_power_w': {
            'unit_from_metrics': str(units10.get(423)),
            'min': float(ac.min()), 'median': float(ac.median()),
            'max': float(ac.max()),
        },
        'poa_irradiance': {
            'unit_from_metrics': str(units10.get(421)),
            'min': float(poa.min()), 'median': float(poa.median()),
            'max': float(poa.max()),
            'has_negative_values': bool((poa < 0).any()),
        },
    }

    # System 1430 wide CSV calc_scale verification
    w1430 = sorted((base / 'wide_1430_2017_01').glob('system_*.csv'))
    df1430 = pd.concat([pd.read_csv(f, low_memory=False) for f in w1430],
                       ignore_index=True)
    m1430 = pd.read_parquet(
        base / 'wide_1430_2017_01' / 'metrics_system_1430.parquet'
    )
    sc_ac = float(m1430.loc[m1430['standard_name'] == 'ac_power__5074',
                            'calc_scale'].iloc[0])
    ac_raw = pd.to_numeric(df1430['ac_power__5074'], errors='coerce')
    dc_raw = pd.to_numeric(df1430['dc_power__5077'], errors='coerce')
    mask = (ac_raw > 1) & (dc_raw > 0)
    ratio_scaled = float((dc_raw[mask] / (ac_raw[mask] * sc_ac)).median())
    out['sample_system1430_wide'] = {
        'dc_capacity_kw': 720.72,
        'time': _time_profile(df1430['measured_on']),
        'has_utc_measured_on_column': 'utc_measured_on' in df1430.columns,
        'columns': [str(c) for c in df1430.columns],
        'ac_calc_scale_from_metrics': sc_ac,
        'dc_power_minus_ac_scaled_median_ratio': ratio_scaled,
        'ac_raw_max': float(ac_raw.max()),
        'dc_raw_max': float(dc_raw.max()),
    }

    # Download and profile a 2022 (GFS-archive-overlapping) 1.34 MW annual CSV
    sid, yr = 14201, 2022
    s3_key = (
        f'pvdaq/csv/pvdata/system_id={sid}/year={yr}/'
        f'{sid}_all_channels_20220101_20221231.csv'
    )
    expected_bytes = 16150034
    d14201 = base / 'annual_14201_2022'
    d14201.mkdir(parents=True, exist_ok=True)
    csv_p = d14201 / Path(s3_key).name
    _fetch_s3_file(f'{S3_OEDI}/{urllib.parse.quote(s3_key)}', csv_p)
    meta_p = d14201 / f'{sid}_system_metadata.json'
    _fetch_s3_file(
        f'{S3_OEDI}/pvdaq/csv/system_metadata/{sid}_system_metadata.json',
        meta_p,
    )
    if csv_p.stat().st_size != expected_bytes:
        raise ValueError(
            f'Size mismatch on {csv_p.name}: {csv_p.stat().st_size}'
        )
    m14201_df = pd.read_csv(csv_p, low_memory=False)
    sys_row = sysm.loc[sysm['system_id'] == sid].iloc[0]
    rec14201 = {
        'system_id': sid, 'year': yr,
        'storage_layout': 'single annual CSV per system (non-Hive)',
        'csv_bytes': int(csv_p.stat().st_size),
        'dc_capacity_kw': float(sys_row['dc_capacity_kW']),
        'timezone_from_systems_csv': str(sys_row['timezone_or_utc_offset']),
        'latitude': float(sys_row['latitude']),
        'longitude': float(sys_row['longitude']),
        'metrics_parquet_available': False,
        'columns': [str(c) for c in m14201_df.columns],
        'value_summary': {},
    }
    if 'measured_on' in m14201_df.columns:
        rec14201['measured_on_time'] = _time_profile(m14201_df['measured_on'])
    if 'utc_measured_on' in m14201_df.columns:
        rec14201['utc_measured_on_time'] = _time_profile(
            m14201_df['utc_measured_on'], utc=True
        )
    for c in m14201_df.columns:
        if c in ('measured_on', 'utc_measured_on', 'system_id'):
            continue
        s = pd.to_numeric(m14201_df[c], errors='coerce')
        cl = s[s > -1000]
        if len(cl):
            rec14201['value_summary'][str(c)] = {
                'na_pct': round(float(s.isna().mean() * 100), 2),
                'bad_lt_neg1000_pct': round(
                    float((s <= -1000).mean() * 100), 3
                ),
                'min': float(cl.min()), 'median': float(cl.median()),
                'max': float(cl.max()),
            }
    out['sample_system14201_2022_annual'] = rec14201
    return out


def _pvod_anchor() -> dict:
    """Collect measured PVOD baseline timings and frame sizes (no refit)."""
    a = {}
    df = pd.read_parquet(
        ROOT / 'projects/pv_pvod_day_ahead/data' / 'pvod_15min.parquet'
    )
    a['raw_rows'] = int(len(df))
    a['stations'] = int(df['station'].nunique())
    a['columns'] = [str(c) for c in df.columns]
    a['time_bjt'] = _time_profile(df['valid_bjt'])
    rep = ROOT / 'projects/pv_pvod_day_ahead/reports'
    fsum = pd.read_csv(rep / 'business_day_ahead/fold_summary.csv')
    a['business_folds'] = int(len(fsum))
    a['sum_train_rows'] = int(fsum['n_train_rows'].sum())
    a['mean_train_rows_per_fold'] = float(fsum['n_train_rows'].mean())
    a['mean_train_days_per_fold'] = float(fsum['n_train_days'].mean())
    a['primary_summary'] = json.loads(
        (rep / 'business_day_ahead/summary.json').read_text(encoding='utf-8')
    )
    times = {}
    for tag in ['business_day_ahead', 'anen_business_day_ahead',
                'larson_business_day_ahead']:
        fdf = pd.read_csv(rep / tag / 'fold_summary.csv')
        times[tag] = round(float(fdf['elapsed_sec'].sum()), 2)
    mc = json.loads(
        (rep / 'method_controls_105083/summary.json').read_text(
            encoding='utf-8'
        )
    )
    times['method_controls_3seed_xgb_rf_ols14_total_sec'] = float(
        mc['elapsed_total_sec']
    )
    cu = json.loads(
        (rep / 'cross_unet_business_day_ahead/summary.json').read_text(
            encoding='utf-8'
        )
    )
    times['cross_unet_timing_sec'] = cu['timing_sec']
    # MATNet measured smoke per-epoch times from local benchmark logs
    bench = {}
    logs = ROOT / 'projects/pv_pvod_day_ahead/logs'
    for name in ['matnet_bench_s96_b16', 'matnet_bench_s24_b128']:
        p = logs / name / 'smoke_fold_summary.csv'
        if p.is_file():
            bdf = pd.read_csv(p)
            bench[name] = {
                'mean_elapsed_per_fold_for_5_ep_sec': round(
                    float(bdf['elapsed_sec'].mean()), 3
                ),
                'n_folds_sampled': int(len(bdf)),
                'mean_windows': round(float(bdf['n_fit_windows'].mean()), 1),
            }
    times['matnet_measured_smoke'] = bench
    a['measured_times'] = times
    return a


def main() -> int:
    """Run all dataset profilers and write structured summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f'{OUT_DIR} not empty; pass --overwrite to update'
        )

    prof = {}
    print('[1/5] Profiling FETS ...', flush=True)
    prof['fets'] = _profile_fets()
    print('[2/5] Profiling EnergyTS ...', flush=True)
    prof['energyts'] = _profile_energyts()
    print('[3/5] Profiling GEFCom2014 ...', flush=True)
    prof['gefcom2014'] = _profile_gefcom()
    print('[4/5] Profiling PVDAQ ...', flush=True)
    prof['pvdaq'] = _profile_pvdaq()
    print('[5/5] Loading PVOD measured anchors (no training) ...', flush=True)
    prof['pvod_anchor'] = _pvod_anchor()

    # Local already-downloaded smaller datasets summary from saved profiles
    mipv_p = DATA / 'profiles' / 'mipv_xlsx.json'
    prof['mipv_local_xlsx_profile_saved'] = mipv_p.is_file()
    dkasc = {}
    for p in sorted((DATA / 'dkasc_mirror').glob('*.csv')):
        df = pd.read_csv(p)
        tp = _time_profile(df['Date'])
        dkasc[p.name] = {'shape': list(df.shape), 'columns': list(df.columns),
                         'time': tp}
    prof['dkasc_mirror'] = dkasc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detail_p = OUT_DIR / 'dataset_profiles_detail.json'
    detail_p.write_text(
        json.dumps(prof, ensure_ascii=False, indent=2, default=str) + '\n',
        encoding='utf-8',
    )
    print(f'Wrote detail JSON: {detail_p}', flush=True)
    # Concise console digest for verification
    print('FETS categories:', json.dumps(
        prof['fets']['categories'], ensure_ascii=False
    ))
    print('FETS PV dirs:', prof['fets']['pv_target_dirs'])
    print('EnergyTS groups:', json.dumps(
        prof['energyts']['groups'], ensure_ascii=False
    )[:2000])
    print('EnergyTS PV members:', prof['energyts']['pv_file_members'][:15])
    print('GEFCom zones 1:', prof['gefcom2014']['zones'].get('1'))
    print('PVDAQ 14201 summary:', json.dumps(
        {k: v
         for k, v in prof['pvdaq']['sample_system14201_2022_annual'].items()
         if k != 'value_summary'}, ensure_ascii=False)[:2000]
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
