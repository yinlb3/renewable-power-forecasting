# -*- coding: utf-8 -*-
# Founded: 2026-12-30
# Modified: 2026-12-31
# @author yinlb
"""Artifact reuse: locate and verify persisted per-run predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

_REQUIRED_COLUMNS = ('station', 'day', 'slot', 'y', 'cap_mw', 'lead_day')
_FP_VOLATILE = ('cache_norm_fit_hashes',)


def config_fingerprint(cfg: dict) -> str:
    """SHA-256 of the effective arm config (data/prompt/model/training).

    Only sections that change trained weights or predictions are hashed;
    output-only sections (metrics, estimates, experiments) are excluded.
    Run-level seed overrides and cache fit-hash lists (derived runtime
    state) are dropped so the hash is stable across seeds.
    """
    keep = {}
    for sec in ('data', 'protocol', 'split', 'strategy', 'features',
                'target', 'site', 'prompt', 'model', 'training'):
        sub = dict(cfg.get(sec, {}))
        if sec == 'training':
            sub.pop('seeds', None)
        if sec == 'model':
            for k in _FP_VOLATILE:
                sub.pop(k, None)
        keep[sec] = sub
    blob = json.dumps(keep, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def data_fingerprint(frame, n_train: int = 0, n_val: int = 0,
                     n_test: int = 0) -> str:
    """Hash test-set label keys/capacity plus split sizes (no preds)."""
    h = hashlib.sha256()
    cols = ['station', 'day', 'slot', 'y', 'cap_mw']
    sub = frame[cols].sort_values(['station', 'day', 'slot'])
    for c in cols:
        arr = sub[c].to_numpy()
        if arr.dtype.kind in ('U', 'O', 'S'):
            h.update('\n'.join(map(str, arr.tolist())).encode('utf-8'))
        else:
            h.update(np.ascontiguousarray(arr).tobytes())
    h.update(f'|{int(n_train)}|{int(n_val)}|{int(n_test)}'.encode())
    return h.hexdigest()


def artifact_stem(tag: str, label: str, seed: int) -> str:
    """Return the shared stem for prediction and meta files."""
    return f'{tag}_{label}_s{int(seed)}'


def pred_path(directory: Path, tag: str, label: str, seed: int) -> Path:
    """Return the prediction parquet path for one run entry."""
    return Path(directory) / f'{artifact_stem(tag, label, seed)}_preds.parquet'


def meta_path(directory: Path, tag: str, label: str, seed: int) -> Path:
    """Return the run metadata JSON path for one run entry."""
    return Path(directory) / f'{artifact_stem(tag, label, seed)}_meta.json'


class ArtifactReuse:
    """Find previously trained run artifacts so stages run once only."""

    def __init__(self, cfg: dict, out_dir: Path) -> None:
        a_cfg = cfg['experiments']['artifacts']
        self._enabled = bool(a_cfg['reuse'])
        self._out_dir = Path(out_dir)
        dirs = [Path(x) for x in (a_cfg['source_dirs'] or []) if str(x)]
        root = str(a_cfg['root'] or '')
        if root:
            dirs.append(Path(root))
        self._dirs = dirs
        self._cfg_fp = config_fingerprint(cfg)

    @property
    def config_fp(self) -> str:
        """Config fingerprint expected for reuse matches."""
        return self._cfg_fp

    @property
    def enabled(self) -> bool:
        """Whether reuse lookup is enabled in config."""
        return self._enabled

    def _candidate_paths(self, tag: str, label: str, seed: int) -> list:
        """Ordered candidate directories: current run then sources."""
        cands = [self._out_dir]
        for d in self._dirs:
            if d in cands:
                continue
            cands.append(d)
            if d.is_dir():
                for sub in sorted(d.iterdir()):
                    if sub.is_dir() and sub not in cands:
                        cands.append(sub)
        return cands

    def find(self, tag: str, label: str, seed: int, expect_fp=None):
        """Return (frame, hist) from a valid prior artifact, else None.

        A candidate is reused only when its meta records the same config
        fingerprint as the current run; legacy artifacts without a
        fingerprint are never reused. ``expect_fp`` (dict with ``cfg_fp``
        and optional ``data_fp``) overrides the config fingerprint.
        """
        if not self._enabled:
            return None
        exp_cfg = (expect_fp or {}).get('cfg_fp', self._cfg_fp)
        exp_data = (expect_fp or {}).get('data_fp')
        for d in self._candidate_paths(tag, label, seed):
            pp = pred_path(d, tag, label, seed)
            mp = meta_path(d, tag, label, seed)
            if not pp.is_file() or not mp.is_file():
                continue
            try:
                meta = json.loads(mp.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            if (meta.get('tag') != tag or meta.get('label') != label
                    or int(meta.get('seed', -1)) != int(seed)):
                continue
            cols = tuple(meta.get('columns', []))
            if not set(_REQUIRED_COLUMNS).issubset(cols) or label not in cols:
                continue
            if exp_cfg is None or meta.get('config_fp') != exp_cfg:
                continue
            if exp_data is not None and meta.get('data_fp') != exp_data:
                continue
            frame = pd.read_parquet(pp)
            if len(frame) == 0 or not set(
                    _REQUIRED_COLUMNS).issubset(frame.columns):
                continue
            hist = dict(meta.get('hist', {}))
            hist['reused'] = True
            hist['reuse_source'] = str(pp)
            return frame, hist
        return None

    def save(self, tag: str, label: str, seed: int, frame,
             hist: dict, cfg_fp: str | None = None,
             data_fp: str | None = None) -> None:
        """Persist prediction frame and metadata for future reuse."""
        self._out_dir.mkdir(parents=True, exist_ok=True)
        pp = pred_path(self._out_dir, tag, label, seed)
        keep = list(frame.columns)
        frame.to_parquet(pp, index=False)
        meta = {
            'tag': tag, 'label': label, 'seed': int(seed),
            'columns': keep, 'rows': int(len(frame)),
            'config_fp': cfg_fp if cfg_fp is not None else self._cfg_fp,
            'data_fp': data_fp,
            'hist': hist,
        }
        mp = meta_path(self._out_dir, tag, label, seed)
        mp.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, default=str),
            encoding='utf-8',
        )

    def copy(self) -> 'ArtifactReuse':
        """Return an independent reuse object with the same search paths."""
        cp = ArtifactReuse({
            'experiments': {'artifacts': {
                'reuse': self._enabled,
                'root': '',
                'source_dirs': [str(d) for d in self._dirs],
            }},
        }, self._out_dir)
        cp._cfg_fp = self._cfg_fp
        return cp
