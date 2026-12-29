# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Unified data bundle builder for pvod_window_stack and external_runs."""

import copy

import numpy as np
import pandas as pd

from .datasets import (
    extract_run_window, fit_train_scaler, load_external_table,
    load_pvod_grids, load_pvod_raw,
)
from .preprocess import FeatureScaler
from .prompting import PromptBuilder
from .sampling import (
    WindowDataset, _pack_rows, build_pvod_dataset, compute_day_splits,
    compute_run_slices, fit_pvod_scaler,
)
from .site import SiteTable, load_site_table
from .utils import resolve_path


class DataBundle:
    """Container holding train/val/test WindowDataset and shared objects."""

    def __init__(self, train_ds: WindowDataset, val_ds: WindowDataset,
                 test_ds: WindowDataset, scaler: FeatureScaler,
                 site_table: SiteTable, prompt_builder: PromptBuilder,
                 builder=None) -> None:
        self._train = train_ds
        self._val = val_ds
        self._test = test_ds
        self._scaler = scaler
        self._sites = site_table
        self._pb = prompt_builder
        self._builder = builder

    @property
    def train(self) -> WindowDataset:
        return self._train

    @property
    def val(self) -> WindowDataset:
        return self._val

    @property
    def test(self) -> WindowDataset:
        return self._test

    @property
    def scaler(self) -> FeatureScaler:
        return self._scaler.copy()

    @property
    def site_table(self) -> SiteTable:
        return self._sites.copy()

    @property
    def prompt_builder(self) -> PromptBuilder:
        return self._pb.copy()

    def datasets(self) -> dict[str, WindowDataset]:
        return {'train': self._train, 'val': self._val, 'test': self._test}

    def copy(self) -> 'DataBundle':
        return copy.deepcopy(self)

    @property
    def can_rebuild(self) -> bool:
        """Whether this bundle can be rebuilt under a new config."""
        return self._builder is not None

    def rebuild(self, cfg: dict) -> 'DataBundle':
        """Rebuild datasets under cfg (e.g. to toggle history features)."""
        if self._builder is None:
            raise RuntimeError('DataBundle was built without a rebuilder.')
        return self._builder(cfg)


def _pvod_bundle(cfg: dict, pb: PromptBuilder) -> DataBundle:
    """Build DataBundle from PVOD window stack source."""
    grids, site_table = load_pvod_grids(cfg)
    day_splits = compute_day_splits(grids, cfg)
    scaler = fit_pvod_scaler(grids, day_splits['train'], cfg)
    tr = build_pvod_dataset(
        grids, day_splits['train'], scaler, site_table, pb, cfg, 'train')
    va = build_pvod_dataset(
        grids, day_splits['val'], scaler, site_table, pb, cfg, 'val')
    te = build_pvod_dataset(
        grids, day_splits['test'], scaler, site_table, pb, cfg, 'test')
    return DataBundle(tr, va, te, scaler, site_table, pb,
                      builder=lambda c: _pvod_bundle(c, PromptBuilder(c)))


def _ext_ds(sel_runs: dict, bmap: dict, site_table: SiteTable,
            scaler: FeatureScaler, pb: PromptBuilder, cfg: dict,
            fit_scaler: bool) -> tuple[WindowDataset, FeatureScaler]:
    """Build external-run WindowDataset; fit scaler on train only."""
    lead_on = cfg['strategy']['lead_conditioning'] == 'feature'
    w_days = int(cfg['split']['window_days'])
    spd = int(cfg['protocol']['steps_per_day'])
    L = w_days * spd
    xs, yus, yms, caps, ms, css, dls, sts, d0s, sv, texts = (
        [] for _ in range(11))
    leads = []
    for s in sorted(sel_runs.keys()):
        for rt in sel_runs[s]:
            blk = bmap[s].get(rt)
            if blk is None:
                continue
            xs.append(blk['x'])
            leads.append(blk['lead_norm'])
            yus.append(blk['yu'])
            yms.append(blk['ym'])
            caps.append(blk['cap'])
            ms.append(blk['mask'])
            css.append(blk['cs'])
            dls.append(blk['day_arr'])
            sts.append(s)
            d0s.append(blk['start_day'])
            texts.append(pb.build_text(blk['ghi'], blk[
                        'cz'], site_table.get(s)))
            svec = site_table.get(s).vector()
            if not cfg['site']['use_local_features']:
                svec = np.zeros_like(svec)
            sv.append(svec)
    use_sc = scaler.copy()
    if fit_scaler:
        flat = np.concatenate(xs, axis=0) if xs else np.zeros((0, 1))
        use_sc = fit_train_scaler([flat])
    x_out = [use_sc.transform(x).astype('float32') for x in xs]
    if bool(cfg['data'].get('include_history_power', False)):
        Lx = w_days * spd
        nh = 2 * int(cfg['data'].get('history_days', 4))
        x_out = [
            np.concatenate(
                [x, np.zeros((Lx, nh), dtype='float32')], axis=1)
            for x in x_out
        ]
    if lead_on:
        x_out = [
            np.concatenate([x, l[:, None]], axis=1).astype('float32')
            for x, l in zip(x_out, leads)
        ]
    if not x_out:
        from .sampling import _empty_dataset
        return _empty_dataset(cfg), use_sc
    days_mat = np.stack(dls).reshape(len(x_out), L).astype('U10')
    arr = _pack_rows(
        x_out, sv, yus, ms, caps, yms, css, list(days_mat), sts, d0s, texts,
    )
    return WindowDataset(arr, cfg), use_sc


def _external_bundle(cfg: dict, pb: PromptBuilder) -> DataBundle:
    """Build DataBundle from strict external per-run NWP source."""
    ext = load_external_table(cfg)
    raw_pv, _, cap_map = load_pvod_raw(cfg)
    keep_st = sorted(set(cap_map.keys()) & set(
            ext['station'].unique().tolist()))
    cap_map = {s: cap_map[s] for s in keep_st}
    site_table = load_site_table(resolve_path(cfg[
                'paths']['pvod_metadata']), cap_map)
    runs_by_st, bmap = {}, {}
    for s in keep_st:
        es = ext[ext['station'] == s]
        ps = raw_pv[raw_pv['station'] == s]
        runs = sorted(es['run_utc'].unique().tolist())
        runs_by_st[s] = runs
        info = site_table.get(s)
        bmap[s] = {}
        for rt in runs:
            blk = extract_run_window(es, ps, rt, cfg, info)
            if blk is not None:
                bmap[s][rt] = blk
    all_runs = sorted({rt for rl in runs_by_st.values() for rt in rl})
    slices = compute_run_slices(len(all_runs), cfg)
    sel = {}
    for key, sl in slices.items():
        chosen = set(all_runs[sl])
        sel[key] = {s: [rt for rt in runs_by_st[
                    s] if rt in chosen] for s in keep_st}
    tr, scaler = _ext_ds(sel['train'
        ], bmap, site_table, FeatureScaler(), pb, cfg, True)
    va, _ = _ext_ds(sel['val'], bmap, site_table, scaler, pb, cfg, False)
    te, _ = _ext_ds(sel['test'], bmap, site_table, scaler, pb, cfg, False)
    return DataBundle(tr, va, te, scaler, site_table, pb,
                      builder=lambda c: _external_bundle(c, PromptBuilder(c)))


def build_data_bundle(cfg: dict) -> DataBundle:
    """Build train/val/test datasets from configured NWP source."""
    pb = PromptBuilder(cfg)
    src = cfg['strategy']['full_horizon_nwp_source']
    if src == 'pvod_window_stack':
        return _pvod_bundle(cfg, pb)
    if src == 'external_runs':
        return _external_bundle(cfg, pb)
    raise ValueError(f'Unknown full_horizon_nwp_source: {src}')
