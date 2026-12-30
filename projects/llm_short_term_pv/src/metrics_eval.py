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
    if not bases:
        bases = present[:1]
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


def compute_strata(merged: pd.DataFrame, models: list[str],
                   cfg: dict) -> dict[str, pd.DataFrame]:
    """Compute lead-day and NWP clearness-index stratified metrics."""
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
    return {'by_lead_day': lead_df, 'by_cs_stratum': cs_df}
