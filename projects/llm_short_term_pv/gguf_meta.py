# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Read-only GGUF metadata inspector (standard library only).

Usage:
  python gguf_meta.py file1.gguf [file2.gguf ...]
"""

import argparse
import copy
import struct
import sys
from pathlib import Path

WANTED_SUFFIX = (
    '.block_count', '.context_length', '.embedding_length',
    '.attention.head_count', '.attention.head_count_kv',
    '.attention.key_length', '.attention.value_length',
    '.feed_forward_length',
)

T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

SCALAR_FMT = {
    T_UINT8: ('<B', 1), T_INT8: ('<b', 1),
    T_UINT16: ('<H', 2), T_INT16: ('<h', 2),
    T_UINT32: ('<I', 4), T_INT32: ('<i', 4),
    T_FLOAT32: ('<f', 4), T_BOOL: ('<?', 1),
    T_UINT64: ('<Q', 8), T_INT64: ('<q', 8), T_FLOAT64: ('<d', 8),
}


class Reader:
    """Minimal binary GGUF reader for scalar and small-array headers."""

    def __init__(self, data: bytes) -> None:
        self._buf = bytes(data)
        self._pos = 0

    def take(self, n: int) -> bytes:
        """Read next n bytes advancing cursor."""
        b = self._buf[self._pos:self._pos + n]
        self._pos += n
        return b

    def u32(self) -> int:
        """Read uint32 little-endian."""
        return struct.unpack('<I', self.take(4))[0]

    def u64(self) -> int:
        """Read uint64 little-endian."""
        return struct.unpack('<Q', self.take(8))[0]

    def string(self) -> str:
        """Read GGUF length-prefixed UTF-8 string."""
        n = self.u64()
        return self.take(n).decode('utf-8', 'replace')

    def value(self, vtype: int):
        """Read one GGUF scalar or array value by type id."""
        if vtype in SCALAR_FMT:
            fmt, size = SCALAR_FMT[vtype]
            return struct.unpack(fmt, self.take(size))[0]
        if vtype == T_STRING:
            return self.string()
        if vtype == T_ARRAY:
            elem_t = self.u32()
            count = self.u64()
            return [self.value(elem_t) for _ in range(count)]
        raise ValueError(f'Unknown GGUF value type {vtype}')

    def copy(self) -> 'Reader':
        """Return a deep copy."""
        return copy.deepcopy(self)


def _inspect_gguf(path) -> dict:
    """Extract architecture/context dimensions from a GGUF header."""
    with Path(path).open('rb') as fh:
        data = fh.read(32 * 1024 * 1024)
    r = Reader(data)
    if r.take(4) != b'GGUF':
        raise ValueError(f'{path} is not a GGUF file.')
    version = r.u32()
    n_tensors = r.u64()
    n_meta = r.u64()
    found = {'version': version, 'n_tensors': n_tensors}
    for _ in range(min(n_meta, 150)):
        key = r.string()
        if key.startswith('tokenizer.') or key.endswith('.tokens'):
            break
        vt = r.u32()
        val = r.value(vt)
        is_want = key in (
            'general.architecture',
            'general.name',
        )or key.endswith(WANTED_SUFFIX)
        if is_want:
            found[key] = val
    return found


def main() -> int:
    """CLI entry printing GGUF scalar metadata per file."""
    parser = argparse.ArgumentParser(
        description='Read-only GGUF header inspector.',
    )
    parser.add_argument(
        'files',
        nargs='+',
        type=Path,
        help='GGUF files to inspect.',
    )
    args = parser.parse_args()
    rc = 0
    for p in args.files:
        try:
            info = _inspect_gguf(p)
            gb = p.stat().st_size / 1e9
            print(f'=== {p} ({gb:.3f} GB) ===', flush=True)
            for k, v in info.items():
                print(f'  {k}: {v}', flush=True)
        except Exception as exc:
            print(f'ERROR {p}: {exc}', flush=True)
            rc = 1
    return rc


if __name__ == '__main__':
    sys.exit(main())
