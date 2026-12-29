# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Deterministic synthetic data bundle and mock cache for local demos."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bundle import DataBundle
from .datasets import StationGrid, build_features_from_nwp
from .prompting import PromptBuilder
from .sampling import build_pvod_dataset, compute_day_splits, fit_pvod_scaler
from .site import SiteInfo, SiteTable, solar_angles


def make_demo_bundle(
    cfg: dict,
    n_days: int = 80,
    n_stations: int = 3,
)-> DataBundle:
    """Create synthetic StationGrid data with physically plausible curves."""
    d_cfg = cfg['data']
    spd = int(cfg['protocol']['steps_per_day'])
    tz = int(d_cfg['utc_offset_hours'])
    freq_min = int(d_cfg['freq_minutes'])
    cos_floor = np.cos(np.deg2rad(float(d_cfg['zenith_daytime_deg'])))
    stations = [f'st_{i:02d}' for i in range(int(n_stations))]
    site_items = {}
    for i, s in enumerate(stations):
        site_items[s] = SiteInfo(
            s, 38.0 + i, 114.0 + i, 10.0 + 3.0 * i, 30.0 + i,
            180.0, 1.0 + 0.03 * i, 100.0 * (i + 1), 22, float(i % 2),
        )
    site_table = SiteTable(site_items)
    start_utc = pd.Timestamp('2019-01-01 00:00:00') - pd.Timedelta(hours=tz)
    start_utc = start_utc.tz_localize('UTC')
    n_steps = int(n_days) * spd
    grids = {}
    for i, s in enumerate(stations):
        rng = np.random.default_rng(1000 + i)
        ts = pd.date_range(
            start_utc,
            periods=n_steps,
            freq=f'{freq_min}min',
            tz='UTC',
        )
        ts_ser = pd.Series(ts)
        la = np.full(n_steps, site_items[s].lat)
        lo = np.full(n_steps, site_items[s].lon)
        cosz, _, _, _, _ = solar_angles(ts_ser, la, lo)
        cloud = np.clip(
            0.75 + 0.25 * np.sin(np.arange(n_steps) / 37.0 + i),
            0.15,
            1.0,
        )
        ghi = np.maximum(
            cosz,
            0.0,
        )* 900.0 * cloud + rng.normal(0, 12.0, n_steps)
        ghi = np.maximum(ghi, 0.0)
        dni = ghi * 0.65
        tod = (np.arange(n_steps) % spd).astype('float64')
        temp = 18.0 + 8.0 * np.sin(
            2.0 * np.pi * tod / spd,
        )+ rng.normal(0, 1.0, n_steps)
        rh = np.clip(65.0 - 20.0 * cosz, 15.0, 100.0)
        ws = np.maximum(3.0 + rng.normal(0, 1.0, n_steps), 0.1)
        wd = np.mod(np.arange(n_steps) * 3.0, 360.0)
        pres = np.full(n_steps, 1010.0) + rng.normal(0, 2.0, n_steps)
        nwp_map = {
            'nwp_globalirrad': ghi, 'nwp_directirrad': dni,
            'nwp_temperature': temp, 'nwp_humidity': rh,
            'nwp_windspeed': ws, 'nwp_winddirection': wd, 'nwp_pressure': pres,
        }
        nwp_mat = np.stack([nwp_map[c] for c in d_cfg['nwp_columns']], axis=1)
        xb, gh, cz, cs = build_features_from_nwp(
            nwp_mat,
            ts_ser,
            cfg,
            site_items[s],
        )
        cap_val = 10.0 + 3.0 * i
        cap_arr = np.full(n_steps, cap_val)
        y_clean = np.clip(
            ghi / 1000.0 * 0.82 * cap_arr + rng.normal(0, 0.15, n_steps),
            0,
            cap_arr,
        )
        mask = (cz > cos_floor).astype('float32')
        y_u = np.where(
            mask > 0.5,
            np.clip(y_clean / cap_arr, 0, cfg['target']['u_max']),
            0.0,
        )
        nd = int(n_days)
        grids[s] = StationGrid(
            s, [str(d.date()) for d in pd.date_range('2019-01-01', periods=nd)],
            xb.reshape(nd, spd, -1), gh.reshape(nd, spd), cz.reshape(nd, spd),
            cs.reshape(nd, spd), y_u.reshape(nd, spd), y_clean.reshape(nd, spd),
            cap_arr.reshape(
                nd,
                spd,
            ), mask.reshape(nd, spd), site_items[s].vector(),
        )
    pb = PromptBuilder(cfg)
    splits = compute_day_splits(grids, cfg)
    scaler = fit_pvod_scaler(grids, splits['train'], cfg)
    tr = build_pvod_dataset(grids, splits['train'
        ], scaler, site_table, pb, cfg, 'train')
    va = build_pvod_dataset(grids, splits['val'
        ], scaler, site_table, pb, cfg, 'val')
    te = build_pvod_dataset(grids, splits['test'
        ], scaler, site_table, pb, cfg, 'test')
    return DataBundle(tr, va, te, scaler, site_table, pb,
                      builder=lambda c: make_demo_bundle(
                          c, n_days, n_stations))


def write_mock_cache_npz(hashes: list[str], path: Path, dim: int = 64) -> Path:
    """Write a new deterministic mock embedding cache (never overwrites)."""
    p = Path(path).resolve()
    if p.exists():
        raise FileExistsError(f'Refusing to overwrite mock cache: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    uniq = list(dict.fromkeys(hashes))
    rows = []
    for h in uniq:
        seed = int(hashlib.sha256(h.encode('utf-8')).hexdigest()[:12], 16)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(int(dim)).astype(np.float32)
        rows.append(v / max(float(np.linalg.norm(v)), 1e-12))
    vecs = np.stack(
        rows,
        axis=0,
    )if rows else np.zeros((0, dim), dtype='float32')
    meta = {'mock': True, 'model_name': 'demo-mock', 'dim': int(dim)}
    with p.open('xb') as fh:
        np.savez(
            fh,
            hashes=np.asarray(uniq),
            vectors=vecs,
            meta=np.array(json.dumps(meta)),
        )
    return p
