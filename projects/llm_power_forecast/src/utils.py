# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Process-level utilities (seeding, elapsed formatting, device resolution)."""

import copy
import random
import time

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool) -> None:
    """
    Set random seeds once per process/run as required.

    Args:
        seed (int): Random seed value.
        deterministic (bool): Whether to request deterministic CUDA kernels.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic and hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def format_elapsed(seconds: float) -> str:
    """
    Format seconds into a readable duration string.

    Args:
        seconds (float): Elapsed seconds.

    Returns:
        str: Formatted duration.
    """
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem = sec % 60
    if hours > 0:
        return f'{hours}h {minutes:02d}m {rem:05.2f}s'
    return f'{minutes}m {rem:05.2f}s'


def resolve_device(device_name: str) -> torch.device:
    """
    Resolve requested device name safely to an available torch.device.

    Args:
        device_name (str): 'cpu' or 'cuda'.

    Returns:
        torch.device: Resolved device object.

    Raises:
        RuntimeError: If CUDA is requested but unavailable.
    """
    if device_name == 'cpu':
        return torch.device('cpu')
    if device_name == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but is not available.')
        return torch.device('cuda')
    raise ValueError(f'Unsupported device name: {device_name}')


class Timer:
    """
    Lightweight elapsed-time tracker.

    Attributes:
        _start: Monotonic start timestamp.
    """

    def __init__(self) -> None:
        """Initialize timer start."""
        self._start = time.perf_counter()

    def reset(self) -> None:
        """Reset timer start to now."""
        self._start = time.perf_counter()

    def elapsed(self) -> float:
        """
        Return elapsed seconds since start/reset.

        Returns:
            float: Elapsed seconds.
        """
        return time.perf_counter() - self._start

    def copy(self) -> 'Timer':
        """
        Return a deep copy of this timer.

        Returns:
            Timer: Copied timer.
        """
        return copy.deepcopy(self)
