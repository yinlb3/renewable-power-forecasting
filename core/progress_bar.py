# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-31
# @author yinlb
"""Shared progress helpers for unattended experiments.

Interactive terminals get a normal in-place tqdm bar. Redirected logs (the
normal case for unattended runs) get sparse, newline-separated milestones so
saved logs stay small and readable by dashboards.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from typing import Iterable, Iterator

from tqdm import tqdm


def _stamp() -> str:
    """Return a local wall-clock timestamp for milestone lines."""
    return datetime.now().strftime('%H:%M:%S')


def describe_bar(total: int, desc: str, **extra: object) -> tqdm:
    """Build an interactive tqdm bar on stderr (in-place updates only)."""
    return tqdm(
        total=total,
        desc=desc,
        miniters=None,
        mininterval=1.0,
        dynamic_ncols=True,
        file=sys.stderr,
        **extra,
    )


def make_bar(total: int, desc: str) -> tqdm | None:
    """Return a tqdm bar for a TTY, or None when stderr is redirected."""
    if not sys.stderr.isatty():
        return None
    return describe_bar(total, desc)


def emit_milestone(desc: str, elapsed: float, gpu: int | None = None,
                   extra: str = '') -> None:
    """Write one compact status line; the board parses ``[PROGRESS ...]``."""
    gpu_txt = f' gpu={gpu}%' if gpu is not None else ''
    tail = f' {extra}' if extra else ''
    print(
        f'[PROGRESS {_stamp()}] {desc} elapsed={elapsed:.1f}s'
        f'{gpu_txt}{tail}',
        flush=True,
    )


def wrap_iter(items: Iterable[object], total: int, desc: str,
              step_pct: float = 5.0) -> Iterator[object]:
    """Yield items with sparse milestone lines (never ``\\r`` spam)."""
    bar = make_bar(total, desc)
    start = time.time()
    next_pct = float(step_pct)
    last_log = 0
    try:
        for idx, item in enumerate(items, start=1):
            yield item
            if bar is not None:
                bar.update(1)
            pct = 100.0 * idx / max(total, 1)
            if bar is not None:
                if pct >= next_pct or idx == total or idx - last_log >= 10:
                    bar.write(f'[{desc}] {idx}/{total} ({pct:.1f}%)')
                    last_log = idx
                    while next_pct <= pct:
                        next_pct += step_pct
            elif pct >= next_pct or idx == total:
                emit_milestone(desc, time.time() - start,
                               extra=f'step {idx}/{total} ({pct:.1f}%)')
                while next_pct <= pct:
                    next_pct += step_pct
    finally:
        if bar is not None:
            bar.close()
