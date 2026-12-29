# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Station metadata parsing, solar geometry and plane-of-array physics."""

import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd

_ORIENT_AZ = {'north': 0.0, 'east': 90.0, 'south': 180.0, 'west': 270.0}


class SiteInfo:
    """Immutable-style static descriptors for one PV station."""

    def __init__(self, station: str, lat: float, lon: float, cap_mw: float,
                 tilt_deg: float, azimuth_deg: float, dc_ac_ratio: float,
                 inv_rated_kw: float, mps: int, is_mono: float) -> None:
        self._station = str(station)
        self._lat = float(lat)
        self._lon = float(lon)
        self._cap_mw = float(cap_mw)
        self._tilt_deg = float(tilt_deg)
        self._azimuth_deg = float(azimuth_deg)
        self._dc_ac_ratio = float(dc_ac_ratio)
        self._inv_rated_kw = float(inv_rated_kw)
        self._mps = int(mps)
        self._is_mono = float(is_mono)

    @property
    def station(self) -> str:
        """Station identifier."""
        return self._station

    @property
    def lat(self) -> float:
        """Latitude in degrees."""
        return self._lat

    @property
    def lon(self) -> float:
        """Longitude in degrees."""
        return self._lon

    @property
    def cap_mw(self) -> float:
        """Installed AC capacity in MW."""
        return self._cap_mw

    @property
    def tilt_deg(self) -> float:
        """Array tilt in degrees."""
        return self._tilt_deg

    @property
    def dc_ac_ratio(self) -> float:
        """DC-to-AC capacity ratio."""
        return self._dc_ac_ratio

    def vector(self) -> np.ndarray:
        """Return scaled raw static vector for neural conditioning."""
        vals = [
            (self._lat - 38.0) / 5.0,
            (self._lon - 115.0) / 5.0,
            np.log(max(self._cap_mw, 0.1) / 10.0),
            (self._tilt_deg - 33.0) / 10.0,
            self._dc_ac_ratio - 1.0,
            np.log(max(self._inv_rated_kw, 1.0) / 100.0),
            (float(self._mps) - 22.0) / 5.0,
            self._is_mono,
        ]
        return np.asarray(vals, dtype=np.float32)

    def copy(self) -> 'SiteInfo':
        """Return a deep copy."""
        return copy.deepcopy(self)


def _num(pattern: str, text: str, label: str) -> float:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f'Cannot parse {label} from metadata text.')
    return float(m.group(1))


def parse_tilt(raw: str) -> tuple[float, float]:
    """Parse strings like 'South 33' into (tilt_deg, azimuth_deg)."""
    parts = str(raw).replace(',', ' ').split()
    tilt = None
    az = 180.0
    for p in parts:
        low = p.strip().lower().replace('\xb0', '')
        if low in _ORIENT_AZ:
            az = _ORIENT_AZ[low]
        elif low.replace('.', '', 1).isdigit():
            tilt = float(low)
    if tilt is None:
        tilt = _num(r'(\d+(?:\.\d+)?)', str(raw), 'tilt')
    return tilt, az


class SiteTable:
    """Lookup table mapping station id to SiteInfo."""

    def __init__(self, items: dict[str, SiteInfo]) -> None:
        self._items = {k: v.copy() for k, v in items.items()}

    def get(self, station: str) -> SiteInfo:
        """Return SiteInfo for station, raising on unknown station."""
        if station not in self._items:
            raise KeyError(f'Unknown station in SiteTable: {station}')
        return self._items[station].copy()

    def matrix(self, stations: list[str]) -> np.ndarray:
        """Stack SiteInfo vectors in given station order (N, F_site)."""
        return np.stack([self._items[s].vector() for s in stations], axis=0)

    @property
    def dim(self) -> int:
        """Feature dimension of SiteInfo.vector()."""
        return 8

    def copy(self) -> 'SiteTable':
        """Return a deep copy."""
        return copy.deepcopy(self)


def load_site_table(metadata_csv: Path, cap_map: dict) -> SiteTable:
    """Load PVOD metadata.csv and cross-check capacity against parquet."""
    p = Path(metadata_csv)
    if not p.is_file():
        raise FileNotFoundError(f'Metadata CSV not found: {p}')
    mdf = pd.read_csv(p)
    out = {}
    for _, row in mdf.iterrows():
        sid = str(row['Station_ID'])
        if sid not in cap_map:
            continue
        cap_mw = float(cap_map[sid])
        mod_txt = str(row['Module'])
        inv_txt = str(row['Inverters'])
        lay_txt = str(row['Layout'])
        pmax = _num(r'Pmax:\s*([\d.]+)', mod_txt, 'Pmax')
        n_panels = float(row['Panel_Number'])
        dc_kw = pmax * n_panels / 1000.0
        dc_ac = dc_kw / max(cap_mw * 1000.0, 1e-6)
        inv_kw = _num(r'Rated power:\s*([\d.]+)', inv_txt, 'inv power')
        mps = int(round(_num(r'modules per string:\s*(\d+)', lay_txt, 'mps')))
        tilt, az = parse_tilt(row['Array_Tilt'])
        tech = str(row['PV_Technology']).lower()
        mono = 1.0 if 'mono' in tech else 0.0
        out[sid] = SiteInfo(
            sid, float(row['Latitude']), float(row['Longitude']), cap_mw,
            tilt, az, dc_ac, inv_kw, mps, mono,
        )
    if not out:
        raise RuntimeError('No metadata rows matched parquet stations.')
    return SiteTable(out)


def solar_angles(ts_utc: pd.Series, lat: np.ndarray,
                 lon: np.ndarray) -> tuple[np.ndarray, ...]:
    """Compute cos(zenith), azimuth, hour angle trig terms per timestamp.

    Uses UTC timestamps and site longitude/latitude (NOAA-style equations),
    consistent with verified PVOD solar geometry conventions.
    """
    t = pd.to_datetime(ts_utc, utc=True)
    doy = t.dt.dayofyear.to_numpy('float64')
    utc_min = (
        t.dt.hour.to_numpy('float64') * 60.0
        + t.dt.minute.to_numpy('float64')
        + t.dt.second.to_numpy('float64') / 60.0
    )
    gamma = 2.0 * np.pi / 365.25 * (doy - 1.0 + utc_min / 1440.0)
    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma) - 0.040849 * np.sin(2.0 * gamma)
    )
    decl = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma) + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma) + 0.00148 * np.sin(3.0 * gamma)
    )
    la = np.asarray(lat, dtype=np.float64)
    lo = np.asarray(lon, dtype=np.float64)
    ha = np.deg2rad((utc_min + eqtime + 4.0 * lo) / 4.0 - 180.0)
    lat_r = np.deg2rad(la)
    cosz = np.clip(
        np.sin(lat_r) * np.sin(decl)
        + np.cos(lat_r) * np.cos(decl) * np.cos(ha),
        -1.0, 1.0,
    )
    sinz = np.sqrt(np.maximum(1.0 - cosz * cosz, 1e-12))
    sin_az = -np.cos(decl) * np.sin(ha) / sinz
    cos_az = (np.sin(decl) - np.sin(lat_r) * cosz) / (np.cos(lat_r) * sinz)
    az = np.arctan2(sin_az, cos_az)
    return cosz, np.sin(az), np.cos(az), np.sin(ha), np.cos(ha)


def compute_poa(ghi: np.ndarray, dni: np.ndarray, cosz: np.ndarray,
                az: np.ndarray, tilt_deg: float, surf_az_deg: float,
                albedo: float, t_air: np.ndarray | None = None,
                noct_c: float = 45.0, ref_c: float = 20.0,
                ref_wm2: float = 800.0) -> tuple[np.ndarray, np.ndarray]:
    """Plane-of-array irradiance and NOCT-based cell temperature."""
    beta = np.deg2rad(float(tilt_deg))
    sinz = np.sqrt(np.maximum(1.0 - np.asarray(cosz) ** 2, 0.0))
    s_az = np.deg2rad(float(surf_az_deg))
    # az from north clockwise -> east-south orientation alignment
    cos_aoi = np.cos(beta) * cosz + np.sin(beta) * sinz * np.cos(az - s_az)
    cos_aoi = np.clip(cos_aoi, -1.0, 1.0)
    dhi = np.maximum(np.asarray(ghi) - np.asarray(dni) * cosz, 0.0)
    poa_beam = np.asarray(dni) * np.maximum(cos_aoi, 0.0)
    poa_sky = dhi * (1.0 + np.cos(beta)) / 2.0
    poa_gnd = np.asarray(ghi) * float(albedo) * (1.0 - np.cos(beta)) / 2.0
    poa = np.maximum(poa_beam + poa_sky + poa_gnd, 0.0)
    tcell = None
    if t_air is not None:
        tcell = np.asarray(t_air) + (float(noct_c) - float(ref_c)) / float(
            ref_wm2
        ) * poa
    return poa, tcell
