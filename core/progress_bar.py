# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-23
# @author yinlb
"""Shared progress helper for unattended baseline experiments."""

from __future__ import annotations

import sys
import time
from typing import Iterable, Iterator

from tqdm import tqdm


def make_bar(total: int, desc: str) -> tqdm:
    """
    Build a tqdm progress bar on stderr with flush-friendly settings.

    Args:
        total (int): Total number of iterations.
        desc (str): Short English label shown on the bar.

    Returns:
        tqdm: Configured progress bar instance.
    """
    return tqdm(
        total=total,
        desc=desc,
        miniters=1,
        mininterval=0.5,
        dynamic_ncols=True,
        file=sys.stderr,
    )


def wrap_iter(items: Iterable[object], total: int, desc: str,
              step_pct: float = 5.0) -> Iterator[object]:
    """
    Yield items with tqdm bar plus periodic milestone lines on stderr.

    Emits one flushed summary line every ~5% (and at least every 10 items
    or on completion) so long CPU runs stay observable in saved logs.

    Args:
        items (Iterable[object]): Items to iterate over.
        total (int): Expected item count.
        desc (str): Progress label.
        step_pct (float): Milestone percentage interval.

    Yields:
        object: Next item from input iterable.
    """
    bar = make_bar(total, desc)
    start = time.time()
    next_pct = step_pct
    last_log = 0
    try:
        for idx, item in enumerate(items, start=1):
            yield item
            bar.update(1)
            now = time.time()
            pct = 100.0 * idx / max(total, 1)
            if pct >= next_pct or idx == total or idx - last_log >= 10:
                elapsed = now - start
                rate = idx / max(elapsed, 1e-6)
                eta = max(0.0, (total - idx) / max(rate, 1e-9))
                bar.write(
                    f'[{desc}] {idx}/{total} ({pct:.1f}%) '
                    f'elapsed={elapsed:.1f}s eta={eta:.1f}s',
                    file=sys.stderr,
                )
                bar.refresh()
                last_log = idx
                while next_pct <= pct:
                    next_pct += step_pct
    finally:
        bar.close()
