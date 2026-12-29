# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Two-cutpoint chronological splits and PyTorch window datasets."""

import copy

import numpy as np
import torch
from torch.utils.data import Dataset

from .datasets import StationGrid
from .preprocess import FeatureScaler
from .prompting import PromptBuilder
from .site import SiteTable


def _slice_parts(n: int, cfg: dict) -> tuple[slice, slice, slice]:
    """Compute (train, val, test) slices over a length-n sequence."""
    sp = cfg['split']
    spd = int(cfg['protocol']['steps_per_day'])
    emb = int(round(float(sp['embargo_steps']) / float(spd)))
    i1, i2 = int(n * float(sp['pos1'])), int(n * float(sp['pos2']))
    a1 = max(0, i1 - emb)
    b1 = min(n, i1 + emb)
    b2 = max(b1, min(n, i2 - emb))
    b3 = min(n, i2 + emb)
    return slice(0, a1), slice(b1, b2), slice(b3, n)


def compute_day_splits(grids: dict[str, StationGrid],
                       cfg: dict) -> dict[str, dict[str, list[int]]]:
    """Return {'train'|'val'|'test': {station: day_position_list}}."""
    mode = cfg['split']['mode']
    out = {'train': {s: [] for s in grids}, 'val': {s: [
            ] for s in grids}, 'test': {s: [] for s in grids}}
    if mode == 'per_station':
        for s, g in grids.items():
            tr, va, te = _slice_parts(g.n_days, cfg)
            out['train'][s] = list(range(g.n_days))[tr]
            out['val'][s] = list(range(g.n_days))[va]
            out['test'][s] = list(range(g.n_days))[te]
        return out
    all_days = sorted({d for g in grids.values() for d in g.days})
    tr, va, te = _slice_parts(len(all_days), cfg)
    for s, g in grids.items():
        pos = {d: i for i, d in enumerate(g.days)}
        out['train'][s] = [pos[d] for d in all_days[tr] if d in pos]
        out['val'][s] = [pos[d] for d in all_days[va] if d in pos]
        out['test'][s] = [pos[d] for d in all_days[te] if d in pos]
    return out


def compute_run_slices(n_runs: int, cfg: dict) -> dict[str, slice]:
    """Compute chronological train/val/test slices over sorted run list."""
    sp = cfg['split']
    spd = int(cfg['protocol']['steps_per_day'])
    rpd = int(cfg['strategy']['runs_per_day'])
    emb_days = float(sp['embargo_steps']) / float(spd)
    emb_runs = int(round(emb_days * rpd))
    i1, i2 = int(n_runs * float(sp['pos1'])), int(n_runs * float(sp['pos2']))
    a1 = max(0, i1 - emb_runs)
    b1 = min(n_runs, i1 + emb_runs)
    b2 = max(b1, min(n_runs, i2 - emb_runs))
    b3 = min(n_runs, i2 + emb_runs)
    return {'train': slice(0, a1), 'val': slice(
            b1, b2), 'test': slice(b3, n_runs)}


class WindowDataset(Dataset):
    """Tensor-ready dataset holding fixed-window samples and metadata."""

    def __init__(self, arrays: dict, cfg: dict) -> None:
        self._x = np.asarray(arrays['x'], dtype=np.float32)
        self._site = np.asarray(arrays['site'], dtype=np.float32)
        self._y = np.asarray(arrays['y'], dtype=np.float32)
        self._m = np.asarray(arrays['mask'], dtype=np.float32)
        self._cap = np.asarray(arrays['cap'], dtype=np.float64)
        self._ym = np.asarray(arrays['ym'], dtype=np.float64)
        self._cs = np.asarray(arrays['cs'], dtype=np.float64)
        self._day_arr = np.asarray(arrays['day_arr'])
        self._station_arr = np.asarray(arrays['station'])
        self._day0 = np.asarray(arrays['day0'])
        self._prompts = list(arrays['prompts'])
        self._hashes = list(arrays['hashes'])
        n = int(self._x.shape[0])
        t_len = int(cfg['prompt']['max_text_tokens'])
        self._pids = np.zeros((n, t_len), dtype=np.int64)
        self._pmask = np.zeros((n, t_len), dtype=np.int64)
        self._lookup = np.arange(n, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._x.shape[0])

    def __getitem__(self, i: int) -> dict:
        return {
            'x': torch.from_numpy(self._x[i]),
            'site': torch.from_numpy(self._site[i]),
            'y': torch.from_numpy(self._y[i]),
            'mask': torch.from_numpy(self._m[i]),
            'prompt_ids': torch.from_numpy(self._pids[i]),
            'prompt_mask': torch.from_numpy(self._pmask[i]),
            'idx': torch.tensor(int(i), dtype=torch.int64),
            'prompt_lookup': torch.tensor(int(self._lookup[
                        i]), dtype=torch.int64),
        }

    @property
    def x_dim(self) -> int:
        return int(self._x.shape[-1])

    @property
    def site_dim(self) -> int:
        return int(self._site.shape[-1])

    @property
    def horizon_len(self) -> int:
        return int(self._x.shape[1])

    @property
    def prompt_texts(self) -> list[str]:
        return list(self._prompts)

    @property
    def prompt_hashes(self) -> list[str]:
        return list(self._hashes)

    def set_prompt_tensors(self, ids: np.ndarray, mask: np.ndarray) -> None:
        """Set pre-tokenized prompt tensors aligned with sample order."""
        a = np.asarray(ids, dtype=np.int64)
        m = np.asarray(mask, dtype=np.int64)
        if a.ndim != 2 or a.shape[0] != len(self):
            raise ValueError('prompt_ids must have shape (len(dataset), T).')
        self._pids = a
        self._pmask = m

    def permute_prompts(self, order: np.ndarray) -> None:
        """Reassign prompt texts/hashes across samples by a permutation."""
        idx = np.asarray(order, dtype=np.int64)
        n = len(self)
        if idx.shape != (n,) or sorted(idx.tolist()) != list(range(n)):
            raise ValueError('order must be a permutation of sample indices.')
        self._prompts = [self._prompts[int(i)] for i in idx]
        self._hashes = [self._hashes[int(i)] for i in idx]
        t_len = int(self._pids.shape[1])
        self._pids = np.zeros((n, t_len), dtype=np.int64)
        self._pmask = np.zeros((n, t_len), dtype=np.int64)
        self._lookup = np.arange(n, dtype=np.int64)

    def set_prompt_lookup(self, lookup: np.ndarray) -> None:
        """Attach global cache row indices per sample for cache backbones."""
        arr = np.asarray(lookup, dtype=np.int64)
        if arr.ndim != 1 or arr.shape[0] != len(self):
            raise ValueError('prompt_lookup must be 1D with len(dataset).')
        self._lookup = arr

    def meta_arrays(self) -> dict:
        """Arrays used for flattening predictions to core metric frames."""
        return {
            'station': self._station_arr.copy(),
            'day': self._day_arr.copy(),
            'y_mw': self._ym.copy(),
            'cap_mw': self._cap.copy(),
            'mask': self._m.copy(),
            'cs_index': self._cs.copy(),
        }

    def copy(self) -> 'WindowDataset':
        return copy.deepcopy(self)


def _pack_rows(x_l: list, s_l: list, y_l: list, m_l: list, c_l: list,
               ym_l: list, cs_l: list, d_l: list, st_l: list, d0_l: list,
               texts: list[str]) -> dict:
    """Pack per-sample lists into WindowDataset array dictionary."""
    L = x_l[0].shape[0]
    days_2d = np.stack(d_l).astype('U10')
    hashes = [PromptBuilder.hash_text(t) for t in texts]
    n = len(x_l)
    return {
        'x': np.stack(x_l).astype('float32'),
        'site': np.stack(s_l).astype('float32'),
        'y': np.stack(y_l).astype('float32'),
        'mask': np.stack(m_l).astype('float32'),
        'cap': np.stack(c_l).astype('float64'),
        'ym': np.stack(ym_l).astype('float64'),
        'cs': np.stack(cs_l).astype('float64'),
        'day_arr': days_2d.reshape(n, L),
        'station': np.asarray(st_l),
        'day0': np.asarray(d0_l),
        'prompts': texts,
        'hashes': hashes,
    }


def build_pvod_dataset(grids: dict[str, StationGrid],
                       day_idx: dict[str, list[int]],
                       scaler: FeatureScaler, site_table: SiteTable,
                       pb: PromptBuilder, cfg: dict,
                       split_name: str) -> WindowDataset:
    """Build WindowDataset from PVOD day indices (non-crossing windows)."""
    w_days = int(cfg['split']['window_days'])
    stride = int(cfg['split']['window_stride_days'])
    spd = int(cfg['protocol']['steps_per_day'])
    L = w_days * spd
    lead_on = cfg['strategy']['lead_conditioning'] == 'feature'
    pad_tail = split_name in ('val', 'test')
    x_l, s_l, y_l, m_l, c_l, ym_l, cs_l, d_l, st_l, d0_l, texts = (
        [] for _ in range(11))
    for s in sorted(day_idx.keys()):
        idxs = day_idx[s]
        g = grids[s]
        starts = []
        if pad_tail:
            starts = list(range(0, len(idxs), w_days))
        else:
            k = 0
            while k + w_days <= len(idxs):
                starts.append(k)
                k += stride
        for k in starts:
            ln = min(w_days, len(idxs) - k)
            real_pos = idxs[k:k + ln]
            use_pos = real_pos + [real_pos[-1]] * (w_days - ln)
            tk = g.take(use_pos)
            xb = scaler.transform(tk['x'].reshape(-1, g.n_base_features))
            xb = xb.reshape(L, -1).astype('float32')
            flat_m = tk['mask'].reshape(L).copy()
            if pad_tail and ln < w_days:
                flat_m[ln * spd:] = 0.0
            if cfg['data'].get('include_history_power', False):
                gap_h = float(cfg['data'].get('history_cutoff_gap_hours',
                                              16.0))
                gap_steps = int(round(gap_h * 60.0
                                      / float(cfg['data']['freq_minutes'])))
                lags = int(cfg['data'].get('history_days', 4))
                hf = g.history_lag_features(
                    int(idxs[k]), w_days, spd, lags, gap_steps)
                xb = np.concatenate([xb, hf], axis=1).astype('float32')
            if lead_on:
                hr = (
                    np.arange(
                        L, dtype='float32') * float(
                        cfg[
                            'data'][
                            'freq_minutes'])) / 60.0 / max(w_days * 24.0, 1.0)
                dfr = (np.arange(L, dtype='float32') // spd) / float(w_days)
                xb = np.concatenate([xb, hr[:, None], dfr[
                            :, None].astype('float32')], axis=1)
            day_labels = [g.days[i] for i in use_pos]
            pt_days = np.repeat(np.asarray(day_labels), spd).astype('U10')
            pt_days = pt_days[:L]
            svec = g.site_vec()
            if not cfg['site']['use_local_features']:
                svec = np.zeros_like(svec)
            txt = pb.build_text(tk['ghi'].reshape(L)[:L], tk[
                    'cz'].reshape(L)[:L], site_table.get(s))
            x_l.append(xb)
            s_l.append(svec)
            y_l.append(tk['yu'].reshape(L))
            m_l.append(flat_m)
            c_l.append(tk['cap'].reshape(L))
            ym_l.append(tk['ym'].reshape(L))
            cs_l.append(tk['cs'].reshape(L))
            d_l.append(pt_days)
            st_l.append(s)
            d0_l.append(day_labels[0])
            texts.append(txt)
    if not x_l:
        return _empty_dataset(cfg)
    return WindowDataset(_pack_rows(
            x_l, s_l, y_l, m_l, c_l, ym_l, cs_l, d_l, st_l, d0_l, texts), cfg)


def _empty_dataset(cfg: dict) -> WindowDataset:
    """Create an empty dataset with correct rank shapes for error checks."""
    n_steps = int(cfg['split']['window_days']
    ) * int(cfg['protocol']['steps_per_day'])
    arr = {
        'x': np.zeros((0, n_steps, 1), dtype='float32'),
        'site': np.zeros((0, 1), dtype='float32'),
        'y': np.zeros((0, n_steps), dtype='float32'),
        'mask': np.zeros((0, n_steps), dtype='float32'),
        'cap': np.zeros((0, n_steps), dtype='float64'),
        'ym': np.zeros((0, n_steps), dtype='float64'),
        'cs': np.zeros((0, n_steps), dtype='float64'),
        'day_arr': np.zeros((0, n_steps), dtype='U10'),
        'station': np.zeros(0, dtype='U16'),
        'day0': np.zeros(0, dtype='U10'),
        'prompts': [],
        'hashes': [],
    }
    return WindowDataset(arr, cfg)


def fit_pvod_scaler(grids: dict[str, StationGrid],
                    train_idx: dict[str, list[int]],
                    cfg: dict) -> FeatureScaler:
    """Fit scaler on unscaled training windows from training day indices."""
    w_days = int(cfg['split']['window_days'])
    stride = int(cfg['split']['window_stride_days'])
    mats = []
    for s, idxs in train_idx.items():
        for k in range(0, max(0, len(idxs) - w_days + 1), stride):
            sub = grids[s].take(idxs[k:k + w_days])
            mats.append(sub['x'].reshape(-1, grids[s].n_base_features))
    from .datasets import fit_train_scaler
    return fit_train_scaler(mats)
