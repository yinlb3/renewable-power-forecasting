# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-29
# @author yinlb
"""Document loading, page tracking and glyph cleaning for paper digests."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import digest_cfg as cfg
import paper_reader

NOISE_AUTHOR = re.compile(
    r'^[\w .&-]+\s+/\s+(?:Solar Energy|Renewable Energy|'
    r'Applied Energy|Energy and Buildings)\b',
)


def _fix_math_glyphs(text: str) -> str:
    """Map common Elsevier MathType glyph artefacts for readability."""
    s = text.replace('/C14', '\u00b0').replace('/C21', '<=')
    s = s.replace('/C0', '-')
    s = re.sub(r'/C2(?!\d)', 'x ', s)
    s = s.replace('\u00fe', '+').replace('\u00bc', '=')
    s = s.replace('\u00f0', '(').replace('\u00de', ')')
    s = re.sub(r'\b0:(\d{2})\b', r'0.\1', s)
    return s


def clean_page(body: str) -> str:
    """Strip running headers, NULs and ligatures from one page body."""
    lines = list()
    raw_lines = body.splitlines()
    n_raw = len(raw_lines)
    for idx, line in enumerate(raw_lines):
        s = line.replace('\x00', '').strip()
        if not s or cfg.NOISE_LINE.match(s) or NOISE_AUTHOR.match(s):
            continue
        if cfg.ZH_NOISE_LINE.match(s):
            continue
        if re.match(r'^\d{1,4}$', s) and (idx < 6 or idx >= n_raw - 6):
            continue
        if re.match(r'^Nature Communications\s*\|\s*\(20\d\d\)', s):
            continue
        lines.append(s)
    text = '\n'.join(lines).translate(cfg.LIGATURES)
    text = re.sub(r'\b([A-Za-z]{3,})\s+(fi|fl|ff)(?=[a-z])', r'\1\2', text)
    text = re.sub(r'([a-z])-\n([a-z])', r'\1\2', text)
    text = _fix_math_glyphs(text)
    return re.sub(r'\n{3,}', '\n\n', text)


class PaperDoc:
    """
    Page-tagged cleaned text of one paper with offset lookup.

    Attributes:
        _path: Original PDF or cached text path.
        _pages: Cleaned pages as (page_number, body) pairs.
        _text: Concatenated text with internal [[Pn]] page markers.
        _marks: Sorted (offset_after_marker, page_number) tuples.
        _full_chars: Total cleaned body characters without markers.
    """

    def __init__(self, path: Path) -> None:
        """
        Load cached text (extracting PDF via paper_reader if needed).

        Args:
            path (Path): PDF file or .txt cache file path.
        """
        self._path = path.resolve()
        txt_file = paper_reader.ensure_text(self._path)
        raw = txt_file.read_text(encoding='utf-8')
        parts = cfg.PAGE_SPLIT.split(raw)
        pages: list[tuple[int, str]] = list()
        if len(parts) == 1:
            pages.append((1, clean_page(parts[0])))
        else:
            for i in range(1, len(parts), 2):
                pages.append((int(parts[i]), clean_page(parts[i + 1])))
        self._pages = pages

        segs: list[str] = list()
        marks: list[tuple[int, int]] = list()
        pos = 0
        for pno, body in pages:
            tag = f'\n[[P{pno}]]\n'
            segs.append(tag)
            marks.append((pos + len(tag), pno))
            pos += len(tag)
            segs.append(body)
            pos += len(body)
        self._text = ''.join(segs)
        self._marks = marks
        self._full_chars = sum(len(b) for _, b in pages)
        self._raw_head = raw[:9000]

    def text(self) -> str:
        """Return full cleaned text with [[Pn]] markers."""
        return self._text

    def pages(self) -> list[tuple[int, str]]:
        """Return a shallow copy of (page_number, body) pairs."""
        return list(self._pages)

    def full_chars(self) -> int:
        """Return total cleaned character count excluding markers."""
        return self._full_chars

    def raw_head(self) -> str:
        """Return the first 9000 raw text chars for DOI extraction."""
        return self._raw_head

    def page_at(self, pos: int) -> int:
        """Return page number containing character offset pos."""
        lo, hi = 0, len(self._marks) - 1
        ans = self._marks[0][1] if self._marks else 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._marks[mid][0] <= pos:
                ans = self._marks[mid][1]
                lo = mid + 1
            else:
                hi = mid - 1
        return ans

    @staticmethod
    def strip_tags(text: str) -> str:
        """Remove internal [[Pn]] page markers for clean display."""
        return re.sub(r'\s*\[\[P\d+\]\]\s*', ' ', text).strip()

    def copy(self) -> 'PaperDoc':
        """Return a deep copy of this document object."""
        return copy.deepcopy(self)
