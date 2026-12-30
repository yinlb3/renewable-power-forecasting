# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Shared helpers: repo paths, dynamic core loader and progress wrapper."""

import importlib.util
import random
from pathlib import Path

import numpy as np
import torch


def repo_root() -> Path:
    """Return absolute repository root directory."""
    return Path(__file__).resolve().parents[3]


def project_dir() -> Path:
    """Return absolute directory of this subproject."""
    return Path(__file__).resolve().parents[1]


def load_core_file(filename: str, alias: str) -> object:
    """Load a module from core/ by file path without touching path vars."""
    full = repo_root() / 'core' / filename
    if not full.is_file():
        raise FileNotFoundError(f'Missing shared core module: {full}')
    spec = importlib.util.spec_from_file_location(alias, full)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot build import spec for {full}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def progress_iter(items, total: int, desc: str, step_pct: float = 2.0):
    """Iterate with core progress bar (fine step_pct) and safe fallback."""
    pb = load_core_file('progress_bar.py', 'core_progress_bar')
    try:
        yield from pb.wrap_iter(items, total, desc, step_pct=step_pct)
    except ImportError:
        step = max(1, int(max(total, 1) * step_pct / 100.0))
        for i, it in enumerate(items, start=1):
            yield it
            if i % step == 0 or i == total:
                pct = 100.0 * i / max(total, 1)
                print(f'[{desc}] {i}/{total} ({pct:.1f}%)', flush=True)


def set_seed(seed: int) -> None:
    """Seed RNGs and enable deterministic cuDNN/algorithm kernels."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (TypeError, RuntimeError):
            pass


def resolve_path(cfg_path: str) -> Path:
    """Resolve configured path relative to repo root when not absolute."""
    p = Path(cfg_path)
    return p if p.is_absolute() else repo_root() / p


def ensure_new_dir(path: Path) -> Path:
    """Create a brand-new directory or raise to prevent overwrites."""
    p = Path(path).resolve()
    if p.exists():
        raise FileExistsError(f'Output directory already exists: {p}')
    p.mkdir(parents=True, exist_ok=False)
    return p


def fresh_tmp_dir(prefix: str) -> Path:
    """Create a unique scratch directory inside workspace temp/ folder."""
    import uuid
    base = repo_root() / 'temp'
    base.mkdir(parents=True, exist_ok=True)
    p = (base / f'{prefix}{uuid.uuid4().hex[:8]}').resolve()
    p.mkdir(parents=True, exist_ok=False)
    return p
