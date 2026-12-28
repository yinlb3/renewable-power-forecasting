# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-23
# @author yinlb
"""Section detection and atomic chunking for paper texts."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass

import digest_cfg as cfg
import digest_doc


@dataclass
class Section:
    """One section with full range (including child subsections)."""

    sid: int
    label: str
    level: int
    start: int
    end: int
    p_start: int
    p_end: int
    is_ref: bool

    def copy(self) -> 'Section':
        """Return a deep copy of this section."""
        return copy.deepcopy(self)


@dataclass
class Chunk:
    """A non-overlapping passage slice with section context label."""

    text: str
    p_start: int
    p_end: int
    sec_label: str
    level: int
    offset: int

    def copy(self) -> 'Chunk':
        """Return a deep copy of this chunk."""
        return copy.deepcopy(self)


def _dekerning(title: str) -> str:
    """Repair spaced uppercase tokens such as 'I NTRODUCTION'."""
    s = title
    for _ in range(4):
        prev = s
        s = re.sub(r'\b([A-Z]) (?=[A-Z])', r'\1', s)
        s = re.sub(r'\b([B-HJ-Z]) ([a-z]{2,})', r'\1\2', s)
        if s == prev:
            break
    return s


def _valid_num_head(line: str) -> tuple[str, str, int] | None:
    """Return (num, label, level) for a genuine numbered heading."""
    m = cfg.NUM_HEAD.match(line)
    if not m or len(line) > 70:
        return None
    num, title = m.group(1), m.group(2).strip()
    if num.startswith('0'):
        return None
    first = int(num.split('.')[0])
    level = num.count('.') + 1
    if level == 1 and first > 20:
        return None
    if not title or not title[0].isupper():
        return None
    words = title.split()
    if len(words) > 12 or title.endswith(('.', ',', ';')):
        return None
    if title.lower().split()[0] in cfg.MONTHS or 'Ref. [' in title:
        return None
    if re.search(r'\((?:19|20)\d{2}', title):
        return None
    if '+' in title or '|' in title or '>' in title:
        return None
    if re.search(r'\s(?:Forecast|Observation)\s+[A-Z]', title):
        return None
    letters = sum(c.isalpha() for c in title)
    if letters < 3 or letters / max(len(title), 1) < 0.45:
        return None
    return num, f'{num} {_dekerning(title)}', level


def _valid_plain_head(s: str) -> tuple[str, int] | None:
    """Return (label, level) for an unnumbered section heading."""
    if s.lower() in cfg.PLAIN_HEADS and len(s) <= 45:
        return s, 1
    low = s.lower()
    if low.startswith(('received', 'accepted', 'available online',
                       'contents lists', 'check for')):
        return None
    if not (3 <= len(s) <= 58) or not s[0].isupper():
        return None
    words = s.split()
    if not (2 <= len(words) <= 8):
        return None
    if s.endswith(('.', ',', ';', ':')):
        return None
    if any(ch in s for ch in ',;=[]<>+'):
        return None
    if cfg.VERB_WORDS.search(s):
        return None
    if re.search(r'\b(?:Fig|Table|Eq|doi|http)\b', s, re.I):
        return None
    alpha_words = [w for w in words if w[0].isalpha()]
    if len(words) >= 3 and not cfg.LOWER_CONJ.search(s) and alpha_words:
        uppers = sum(w[0].isupper() for w in alpha_words)
        if uppers / len(alpha_words) >= 0.8:
            return None
    letters = sum(c.isalpha() for c in s)
    if letters < 3 or letters / len(s) < 0.55:
        return None
    return s, 2


class SectionParser:
    """
    Stateful heading detector handling numbered, Roman and IEEE styles.

    Attributes:
        _ref_pos: Offset where References section starts.
        _app_pos: Offset where post-reference Appendix starts.
    """

    def __init__(self) -> None:
        """Initialize reference-zone offsets."""
        self._ref_pos = 0
        self._app_pos = 0

    def parse(self, doc: digest_doc.PaperDoc) -> list[Section]:
        """
        Detect non-reference sections with full nested page ranges.

        Args:
            doc (PaperDoc): Cleaned document wrapper.

        Returns:
            list[Section]: Ordered sections including a References marker.
        """
        text = doc.text()
        lines = text.splitlines(True)
        offsets: list[int] = list()
        pos = 0
        for ln in lines:
            offsets.append(pos)
            pos += len(ln)

        n_lines = len(lines)
        unnumbered_style = any(
            l.strip().lower() in ('results', 'methods', 'methodology')
            for l in lines[:n_lines // 2]
        )
        self._ref_pos = len(text)
        self._app_pos = len(text)
        raw_heads: list[tuple[int, str, int, bool]] = list()
        seen_max = 0
        seen_alpha = 0

        for i, ln in enumerate(lines):
            s = ln.strip()
            off = offsets[i]
            if cfg.REF_HEAD.match(s) and off > len(text) * 0.35:
                if self._ref_pos == len(text):
                    self._ref_pos = off
                    raw_heads.append((off, 'References', 1, True))
                continue
            am = cfg.APP_HEAD.match(s)
            if (am and len(s) <= 70
                    and self._ref_pos < off and self._app_pos == len(text)):
                self._app_pos = off
                raw_heads.append((off, s, 1, False))
                continue
            if self._ref_pos <= off < self._app_pos:
                continue
            if self._try_roman_alpha(
                s, off, seen_max, seen_alpha, raw_heads
            ):
                if raw_heads and raw_heads[-1][0] == off:
                    last = raw_heads[-1]
                    if last[2] == 1:
                        seen_max = self._heading_seq(last[1])
                        seen_alpha = 0
                    else:
                        seen_alpha = ord(last[1][0]) - 64
                continue
            if unnumbered_style and s.lower() not in cfg.PLAIN_HEADS:
                ph = _valid_plain_head(s)
                if ph is not None:
                    raw_heads.append((off, ph[0], ph[1], False))
                continue
            vh = _valid_num_head(s)
            if vh is not None:
                num, label, level = vh
                first = int(num.split('.')[0])
                if level == 1:
                    if first <= seen_max:
                        continue
                    seen_max = first
                    seen_alpha = 0
                elif seen_max > 0 and first != seen_max:
                    continue
                raw_heads.append((off, label, level, False))
                continue
            if raw_heads and 'nomenclature' in raw_heads[-1][1].lower():
                continue
            ph = _valid_plain_head(s)
            if ph is not None:
                raw_heads.append((off, ph[0], ph[1], False))

        uniq: list[tuple[int, str, int, bool]] = list()
        for item in sorted(raw_heads, key=lambda x: x[0]):
            if uniq and abs(item[0] - uniq[-1][0]) < 2:
                continue
            uniq.append(item)

        secs: list[Section] = list()
        for idx, (off, label, level, is_ref) in enumerate(uniq):
            end = len(text)
            for nxt_off, _, nxt_level, _ in uniq[idx + 1:]:
                if nxt_level <= level:
                    end = nxt_off
                    break
            secs.append(Section(
                sid=idx + 1, label=label, level=level, start=off, end=end,
                p_start=doc.page_at(off),
                p_end=doc.page_at(max(off, end - 1)), is_ref=is_ref,
            ))
        return secs

    def copy(self) -> 'SectionParser':
        """Return a deep copy of this parser state."""
        return copy.deepcopy(self)

    @staticmethod
    def _heading_seq(label: str) -> int:
        """Extract leading integer sequence from a level-1 label."""
        m = re.match(r'^(\d+)', label)
        if m:
            return int(m.group(1))
        rom = label.split('.')[0].strip()
        return cfg.ROMAN_MAP.get(rom, 0)

    @staticmethod
    def _try_roman_alpha(
        s: str,
        off: int,
        seen_max: int,
        seen_alpha: int,
        raw_heads: list[tuple[int, str, int, bool]],
    ) -> bool:
        """Try Roman level-1 or letter level-2 heading; append if valid."""
        rm = cfg.ROMAN_HEAD.match(s)
        if rm is not None and rm.group(1) in cfg.ROMAN_MAP:
            rval = cfg.ROMAN_MAP[rm.group(1)]
            title = _dekerning(rm.group(2).strip())
            if rval > seen_max and not cfg.VERB_WORDS.search(title):
                raw_heads.append((off, f'{rm.group(1)}. {title}', 1, False))
                return True
        ah = cfg.ALPHA_HEAD.match(s)
        if ah is not None and seen_max > 0:
            aval = ord(ah.group(1)) - 64
            title = _dekerning(ah.group(2).strip())
            if aval > seen_alpha and not title.endswith('.'):
                raw_heads.append((
                    off, f'{ah.group(1)}. {title}', 2, False,
                ))
                return True
        return False


def make_chunks(secs: list[Section], doc: digest_doc.PaperDoc,
                size: int = 850) -> list[Chunk]:
    """Build atomic slices between adjacent headings with zero overlap."""
    text = doc.text()
    bounds = sorted({s.start for s in secs} | {0, len(text)})
    slices: list[tuple[int, int, str, int]] = list()
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        if b - a < 80:
            continue
        covering = [
            s for s in secs if s.start <= a and s.end >= b and not s.is_ref
        ]
        in_ref_gap = any(
            s.is_ref and s.start <= a and s.end >= b for s in secs
        )
        if in_ref_gap or not covering:
            continue
        covering.sort(key=lambda s: s.level)
        deepest = covering[-1]
        lab = (
            f'{covering[-2].label} > {deepest.label}'
            if len(covering) >= 2 else deepest.label
        )
        slices.append((a, b, lab[:88], deepest.level))

    chunks: list[Chunk] = list()
    para_rx = re.compile(r'.+?(?:\n\s*\n|\Z)', re.S)
    for a, b, label, level in slices:
        body = text[a:b]
        paras: list[tuple[int, str]] = list()
        for m in para_rx.finditer(body):
            s = m.group().strip()
            if s:
                lead = len(m.group()) - len(m.group().lstrip())
                paras.append((a + m.start() + lead, s))
        buf = ''
        buf_abs = a
        last_end = a
        for abs_off, p_txt in paras:
            if buf and len(buf) + len(p_txt) + 2 > size:
                chunks.append(_make_chunk(buf, buf_abs, last_end,
                                          label, level, doc))
                buf = ''
            if not buf:
                buf_abs = abs_off
            buf += ('\n' if buf else '') + p_txt
            last_end = abs_off + len(p_txt)
            while len(buf) > int(size * 1.45):
                cut = buf.rfind('. ', 0, size)
                if cut < size // 2:
                    cut = size
                chunks.append(_make_chunk(buf[:cut + 1], buf_abs,
                                          buf_abs + cut, label, level, doc))
                used = min(len(buf), cut + 2)
                buf = buf[used:]
                buf_abs += used
        if len(doc.strip_tags(buf)) >= 80:
            chunks.append(_make_chunk(buf, buf_abs, max(buf_abs, last_end - 1),
                                      label, level, doc))
    return chunks


def _make_chunk(raw: str, start: int, end: int, label: str,
                level: int, doc: digest_doc.PaperDoc) -> Chunk:
    """Construct one Chunk with page numbers resolved via doc."""
    return Chunk(
        text=doc.strip_tags(raw),
        p_start=doc.page_at(start),
        p_end=doc.page_at(max(start, end)),
        sec_label=label,
        level=level,
        offset=start,
    )
