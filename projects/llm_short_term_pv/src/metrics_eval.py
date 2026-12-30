# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Evaluation via shared core/ metrics and day-cluster bootstrap."""

import numpy as np
import pandas as pd

from .sampling import WindowDataset
from .utils import load_core_file


def _cm():
    return load_core_file('metrics.py', 'core_metrics_shared')


def _cb():
    return load_core_file('bootstrap.py', 'core_bootstrap_shared')


def flatten_predictions(ds: WindowDataset, preds: np.ndarray,
                        model_name: str, cfg: dict) -> pd.DataFrame:
    """Flatten window predictions on daytime mask into core metric frame.

    Columns: station, day, slot, y, cap_mw, cs_index, lead_day and model_name
    (predictions in MW). Each (station, day) occurs once for non-overlapping
    test windows.
    """
    meta = ds.meta_arrays()
    mask = meta['mask'] > 0.5
    N, L = mask.shape
    spd = int(cfg['protocol']['steps_per_day'])
    lead_day = np.broadcast_to(np.arange(L) // spd + 1, (N, L))
    slot = np.broadcast_to(np.arange(L)[None, :], (N, L))
    st_mat = np.broadcast_to(meta['station'][:, None], (N, L))
    unit_pred = np.asarray(preds, dtype=np.float64)[:, :L]
    mw_pred = unit_pred * meta['cap_mw']
    df = pd.DataFrame({
        'station': st_mat[mask].astype(str),
        'day': meta['day'][mask].astype(str),
        'slot': slot[mask].astype(np.int64),
        'y': meta['y_mw'][mask].astype(np.float64),
        'cap_mw': meta['cap_mw'][mask].astype(np.float64),
        'cs_index': meta['cs_index'][mask].astype(np.float64),
        'lead_day': lead_day[mask].astype(np.int64),
        str(model_name): mw_pred[mask],
    })
    return df


def merge_model_predictions(frames: dict[str, pd.DataFrame],
                            models: list[str]) -> pd.DataFrame:
    """Merge per-model prediction frames on exact unique point keys."""
    keys = ['station', 'day', 'slot']
    base_models = [m for m in models if m in frames]
    if not base_models:
        raise ValueError('No model predictions available to merge.')
    keep = keys + ['y', 'cap_mw', 'cs_index', 'lead_day']
    out = frames[base_models[0]][keep].copy(
    )
    for m in base_models:
        sub = frames[m][keys + [m]]
        out = out.merge(sub, on=keys, how='inner', validate='one_to_one')
    return out.sort_values(keys).reset_index(drop=True)


def compute_overall(merged: pd.DataFrame, models: list[str],
                    cfg: dict,
                    primary: str = 'ours') -> dict[str, pd.DataFrame]:
    """Compute overall metrics, bootstrap CI/contrasts and DM p-values."""
    cm, cb = _cm(), _cb()
    present = [m for m in models if m in merged.columns]
    rows = []
    for m in present:
        rows.append(cm.basic_metrics(merged, m, include_extended=True))
        rows[-1]['model'] = m
    overall = pd.DataFrame(
        rows,
    ).sort_values('nrmse_cap_pct').reset_index(drop=True)
    bases = [primary] if primary in present else present[:1]
    n_boot = int(cfg['metrics']['n_boot'])
    if n_boot > 0:
        ci_df, con_df = cb.paired_bootstrap(
            merged, n_boot, int(cfg['metrics']['boot_seed']),
            present, bases=bases, include_rel=True,
        )
    else:
        ci_df, con_df = pd.DataFrame(), pd.DataFrame()
    dm_rows = []
    if bool(cfg['metrics']['dm_enabled']) and primary in present:
        for m in present:
            if m == primary:
                continue
            pv = cm.paired_dm_pvalue(
                merged['y'].to_numpy('float64'),
                merged[primary].to_numpy('float64'),
                merged[m].to_numpy('float64'),
                int(cfg['metrics']['dm_lag']), 'two-sided',
            )
            p_less = cm.paired_dm_pvalue(
                merged['y'].to_numpy('float64'),
                merged[primary].to_numpy('float64'),
                merged[m].to_numpy('float64'),
                int(cfg['metrics']['dm_lag']), 'less',
            )
            dm_rows.append({
                'model_a': primary, 'model_b': m,
                'dm_p_two_sided': pv, 'dm_p_ours_less': p_less,
            })
    return {
        'overall': overall, 'bootstrap_ci': ci_df,
        'contrasts': con_df, 'dm': pd.DataFrame(dm_rows),
    }


def _strata_bootstrap(frame: pd.DataFrame, keys: list[str],
                      models: list[str], primary: str, n_boot: int,
                      seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Day-cluster paired bootstrap for nRMSE within each stratum."""
    present = [m for m in models if m in frame.columns]
    ci_rows, co_rows = [], []
    for key, group in frame.groupby(keys, sort=True, dropna=False):
        key_vals = key if isinstance(key, tuple) else (key,)
        key_dict = dict(zip(keys, key_vals))
        y = group['y'].to_numpy('float64')
        cap = group['cap_mw'].to_numpy('float64')
        cluster = group['day'].astype(str)
        squared = pd.DataFrame({
            m: ((group[m].to_numpy('float64') - y) / cap) ** 2
            for m in present})
        squared['cluster'] = cluster.to_numpy()
        sums = squared.groupby('cluster')[present].sum()
        counts = group.groupby(cluster)['y'].size()
        n_clusters = len(sums)
        rng = np.random.default_rng(seed)
        weights = np.zeros((n_boot, n_clusters), dtype='float32')
        for b in range(n_boot):
            weights[b] = np.bincount(
                rng.integers(0, n_clusters, size=n_clusters),
                minlength=n_clusters)
        boot_sum = weights @ sums.to_numpy('float64')
        boot_n = weights @ counts.to_numpy('float64')
        boot_nrmse = np.sqrt(boot_sum / boot_n[:, None]) * 100.0
        point = 100.0 * np.sqrt(
            sums.sum(axis=0).to_numpy('float64') / len(group))
        for i, m in enumerate(present):
            low, high = np.percentile(boot_nrmse[:, i], [2.5, 97.5])
            ci_rows.append({
                **key_dict, 'model': m, 'n': int(len(group)),
                'nrmse_cap_pct': float(point[i]),
                'ci_low': float(low), 'ci_high': float(high)})
        if primary in present:
            bi = present.index(primary)
            for i, m in enumerate(present):
                if m == primary:
                    continue
                diff = boot_nrmse[:, i] - boot_nrmse[:, bi]
                rel = diff / np.maximum(
                    boot_nrmse[:, bi], 1e-12) * 100.0
                co_rows.append({
                    **key_dict,
                    'contrast': f'{m} minus {primary}',
                    'diff_pp': float(np.mean(diff)),
                    'ci_low_pp': float(np.percentile(diff, 2.5)),
                    'ci_high_pp': float(np.percentile(diff, 97.5)),
                    'prob_better': float(np.mean(diff < 0.0)),
                    'rel_change_pct': float(np.mean(rel)),
                    'rel_ci_low_pct': float(np.percentile(rel, 2.5)),
                    'rel_ci_high_pct': float(np.percentile(rel, 97.5)),
                })
    return pd.DataFrame(ci_rows), pd.DataFrame(co_rows)


def compute_strata(merged: pd.DataFrame, models: list[str],
                   cfg: dict, primary: str | None = None
                   ) -> dict[str, pd.DataFrame]:
    """Compute stratified metrics plus per-stratum paired bootstrap CI."""
    cm = _cm()
    present = [m for m in models if m in merged.columns]
    lead_df = cm.grouped_metrics(merged, ['lead_day'], present)
    edges = [float(x) for x in cfg['metrics']['cs_strata_edges']]
    work = merged.copy()
    work['cs_stratum'] = pd.cut(
        work['cs_index'],
        bins=edges,
        include_lowest=True,
    ).astype(str)
    cs_df = cm.grouped_metrics(work, ['cs_stratum'], present)
    out = {'by_lead_day': lead_df, 'by_cs_stratum': cs_df}
    n_boot = int(cfg['metrics']['n_boot'])
    if n_boot > 0 and primary in present:
        seed = int(cfg['metrics']['boot_seed'])
        for keys, frame, tag in (
                (['lead_day'], merged, 'by_lead_day'),
                (['cs_stratum'], work, 'by_cs_stratum')):
            ci, co = _strata_bootstrap(
                frame, keys, present, primary, n_boot, seed)
            out[tag + '_ci'] = ci
            out[tag + '_contrasts'] = co
    return out
