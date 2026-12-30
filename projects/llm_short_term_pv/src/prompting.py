# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Chinese weather-scenario prompt builder driven entirely by config."""

import copy
import hashlib

import numpy as np

from .site import SiteInfo


class PromptBuilder:
    """Render Chinese scenario prompts from cfg['prompt'] and SiteInfo.

    All template strings and regime phrases come from configuration; this
    module holds zero hardcoded prompt sentences.
    """

    def __init__(self, cfg: dict) -> None:
        self._p = copy.deepcopy(cfg['prompt'])
        self._s_cfg = float(cfg['features']['solar_constant'])

    @staticmethod
    def hash_text(text: str) -> str:
        """SHA-256 hex digest for a prompt string."""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def regime_stats(self, ghi: np.ndarray, cosz: np.ndarray) -> tuple:
        """Compute (regime_key, rad_level, var_ratio, ramp_ratio)."""
        g = np.asarray(ghi, dtype=np.float64)
        cz = np.asarray(cosz, dtype=np.float64)
        if g.size == 0:
            raise ValueError('Prompt features require non-empty arrays.')
        denom = np.maximum(self._s_cfg * np.maximum(cz, 0.0), 20.0)
        kt = np.clip(g / denom, 0.0, 1.5)
        rad_level = float(np.mean(kt))
        mean_g = max(float(np.mean(np.maximum(g, 0.0))), 20.0)
        var_ratio = float(np.std(g) / mean_g)
        if g.size > 1:
            ramp_ratio = float(np.mean(np.abs(np.diff(g))) / mean_g)
        else:
            ramp_ratio = 0.0
        th = self._p['thresholds']
        if rad_level < float(th['rad_low']):
            key = 'overcast_low_irradiance'
        elif var_ratio >= float(th['var_high']) and rad_level >= float(
            th['rad_low']
        ):
            key = 'fluctuating_cloud_ramp'
        elif ramp_ratio >= float(th['ramp_high']) and rad_level >= float(
            th['rad_high']
        ):
            key = 'fluctuating_cloud_ramp'
        elif rad_level >= float(th['rad_high']):
            key = 'stable_high_irradiance'
        else:
            key = 'moderate_mixed_irradiance'
        return key, rad_level, var_ratio, ramp_ratio

    def site_text(self, info: SiteInfo) -> str:
        """Render station background sentence from config template."""
        if not self._p['use_site_context']:
            return ''
        return self._p['site_context_template'].format(
            lat=info.lat, lon=info.lon, cap_mw=info.cap_mw,
            tilt=info.tilt_deg, dc_ac_ratio=info.dc_ac_ratio,
        )

    def build_text(self, ghi: np.ndarray, cosz: np.ndarray,
                   info: SiteInfo) -> str:
        """Build complete Chinese prompt text for one target window."""
        parts = []
        if self._p['use_site_context']:
            parts.append(self.site_text(info))
        if self._p['kind'] == 'static':
            parts.append(self._p['static_text'])
            return ' '.join(parts)
        if self._p['kind'] == 'rich':
            parts.append(self._rich_text(ghi, cosz, info))
            return ' '.join(parts)
        key, r_lvl, v_rat, r_rat = self.regime_stats(ghi, cosz)
        phrase = self._p['regime_phrases'][key]
        dyn = self._p['dynamic_template'].format(
            regime=phrase, rad_level=r_lvl,
            var_ratio=v_rat, ramp_ratio=r_rat,
        )
        parts.append(dyn)
        return ' '.join(parts)

    def _daytime_stats(self, g: np.ndarray, cz: np.ndarray) -> tuple:
        """Compute (regime_key, rad_level, var_ratio, ramp_ratio).

        Uses daytime steps (cosz > cos(85 deg)) so that night zeros do not
        dilute the scenario statistics.
        """
        cos_floor = float(np.cos(np.deg2rad(85.0)))
        mask = cz > cos_floor
        if int(mask.sum()) < 4:
            mask = np.ones_like(cz, dtype=bool)
        return self.regime_stats(g[mask], cz[mask])

    def _rich_text(self, ghi: np.ndarray, cosz: np.ndarray,
                   info: SiteInfo) -> str:
        """Render a per-day daytime scenario prompt (7 days)."""
        g = np.asarray(ghi, dtype=np.float64)
        cz = np.asarray(cosz, dtype=np.float64)
        n_days = int(self._p.get('rich_days', 7))
        L = g.size
        spd = L // n_days
        fields = {
            'lat': info.lat, 'lon': info.lon, 'cap_mw': info.cap_mw,
            'tilt': info.tilt_deg, 'dc_ac_ratio': info.dc_ac_ratio,
        }
        for d in range(n_days):
            sl = slice(d * spd, (d + 1) * spd)
            key_d, r_d, v_d, p_d = self._daytime_stats(g[sl], cz[sl])
            fields[f'regime_{d + 1}'] = self._p['regime_phrases'][key_d]
            fields[f'rad_{d + 1}'] = r_d
            fields[f'var_{d + 1}'] = v_d
            fields[f'ramp_{d + 1}'] = p_d
        key, r_lvl, v_rat, r_rat = self._daytime_stats(g, cz)
        fields.update({'regime': self._p['regime_phrases'][key],
                       'rad_level': r_lvl, 'var_ratio': v_rat,
                       'ramp_ratio': r_rat})
        return self._p['rich_template'].format(**fields)

    def copy(self) -> 'PromptBuilder':
        """Return a deep copy."""
        return copy.deepcopy(self)
