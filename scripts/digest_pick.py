# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-29
# @author yinlb
"""Dimension scoring and compact passage selection for evidence digests."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import digest_cfg as cfg
import digest_doc
import digest_sec


def _fmt_pages(p_start: int, p_end: int) -> str:
    """Format page span compactly."""
    return f'p{p_start}' if p_start == p_end else f'p{p_start}-{p_end}'


def _trim_to_budget(txt: str, max_chars: int) -> str:
    """Truncate passage to budget at sentence or line boundary."""
    if len(txt) <= max_chars:
        return txt
    part = txt[:max_chars]
    cut = max(part.rfind('. '), part.rfind('\n'), part.rfind('。'))
    if cut >= max_chars * 0.6:
        part = part[:cut + 1]
    return part.rstrip() + ' [...]'


def _overlap_ratio(a: digest_sec.Chunk, b: digest_sec.Chunk) -> float:
    """Estimate redundancy by word-5-gram set overlap."""
    def grams(s: str) -> set[str]:
        toks = re.findall(r'[a-z0-9]+', s.lower())
        out = {
            ' '.join(toks[i:i + 5])
            for i in range(max(0, len(toks) - 4))
        }
        cjk = ''.join(re.findall(r'[\u4e00-\u9fff]', s))
        if len(cjk) >= 6:
            out.update(cjk[i:i + 4] for i in range(len(cjk) - 3))
        return out
    ga, gb = grams(a.text), grams(b.text)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / min(len(ga), len(gb))


class EvidencePicker:
    """
    Extract per-dimension evidence passages under a bounded budget.

    Attributes:
        _profile: Active profile name (baseline, deep or spec).
        _dims: Ordered tuple of dimension names for this profile.
        _pats: Precompiled regex and weight tuples per dimension.
    """

    def __init__(self, profile: str) -> None:
        """
        Compile patterns for the selected profile.

        Args:
            profile (str): One of baseline, deep, spec.

        Raises:
            ValueError: If profile is unknown.
        """
        if profile not in cfg.PROFILE_DIMS:
            raise ValueError(f'Unknown digest profile: {profile}')
        self._profile = profile
        self._dims = cfg.PROFILE_DIMS[profile]
        self._pats: dict[str, list[tuple]] = dict()
        for d in self._dims:
            self._pats[d] = [
                (re.compile(pat, re.I), float(w))
                for pat, w in cfg.DIMENSIONS[profile][d]
            ]

    def profile(self) -> str:
        """Return the active profile name."""
        return self._profile

    def copy(self) -> 'EvidencePicker':
        """Return a deep copy of this picker."""
        return copy.deepcopy(self)

    def build(self, path: Path, doc: digest_doc.PaperDoc,
              secs: list[digest_sec.Section],
              chunks: list[digest_sec.Chunk], max_chars: int,
              out_dir: Path | None) -> str:
        """
        Build compact digest text and optionally cache it to disk.

        Args:
            path (Path): Source text or PDF path (for output naming).
            doc (PaperDoc): Cleaned document wrapper.
            secs (list[Section]): Detected sections.
            chunks (list[Chunk]): Atomic non-overlapping passages.
            max_chars (int): Target character budget for evidence body.
            out_dir (Path | None): Cache directory or None to skip caching.

        Returns:
            str: Formatted digest text with compression statistics.
        """
        dois = re.findall(
            r'10\.\d{4,9}/[-._;()/:A-Za-z0-9]+', doc.raw_head(),
        )
        doi = dois[0].rstrip('.,;)') if dois else 'unknown'
        full_chars = doc.full_chars()
        full_text = doc.text()
        cjk_n = sum('\u4e00' <= ch <= '\u9fff' for ch in full_text)
        approx_full_tok = cjk_n + int((full_chars - cjk_n) / 4)

        lines: list[str] = list()
        lines.append(f'# Digest: {path.name}')
        lines.append(f'DOI from first page: {doi}')
        lines.append(
            f'Profile={self._profile} | pages={len(doc.pages())} | '
            f'body_chars={full_chars} (~{approx_full_tok} tokens full text)'
        )
        sec_brief = [
            f'{s.sid}:{s.label} ({_fmt_pages(s.p_start, s.p_end)})'
            for s in secs if not s.is_ref and s.level <= 2
        ]
        lines.append('Sections: ' + ' | '.join(sec_brief[:32]))

        base = max(700, int((max_chars - 900) / len(self._dims)))
        pool = 0
        for d in self._dims:
            pats = self._pats[d]
            scored: list[tuple[float, digest_sec.Chunk]] = list()
            for ch in chunks:
                sc = self._score_chunk(ch, pats, d)
                if sc > 0:
                    scored.append((sc, ch))
            scored.sort(key=lambda x: (-x[0], x[1].offset))
            if scored:
                min_sc = max(4.5, scored[0][0] * 0.32)
                scored = [(s, c) for s, c in scored if s >= min_sc]

            cap_dim = min(base * 2, max(600, base + pool))
            k_want = cfg.DIM_TOP_K[d]
            used_dim = 0
            blocks: list[str] = list()
            chosen: list[digest_sec.Chunk] = list()
            for sc, ch in scored:
                if len(blocks) >= k_want or used_dim >= cap_dim * 0.85:
                    break
                if any(_overlap_ratio(ch, prev) > 0.32 for prev in chosen):
                    continue
                allow = min(560, cap_dim - used_dim)
                if allow < 200:
                    break
                snippet = self._select_passage(ch, pats, allow)
                blocks.append(
                    f'[{_fmt_pages(ch.p_start, ch.p_end)} | {ch.sec_label} '
                    f'| s={sc:.1f}]\n{snippet}'
                )
                used_dim += len(blocks[-1])
                chosen.append(ch)

            pool = self._update_pool(pool, base, used_dim)
            lines.append(f'\n## {d} ({len(blocks)} passages)')
            if blocks:
                lines.extend(blocks)
            else:
                lines.append('[No strong passage matched; use read or find.]')

        body = '\n'.join(lines) + '\n'
        body_cjk = sum('\u4e00' <= ch <= '\u9fff' for ch in body)
        approx_out_tok = body_cjk + int((len(body) - body_cjk) / 4)
        tok_ratio = approx_out_tok / max(approx_full_tok, 1) * 100
        ratio = len(body) / max(full_chars, 1) * 100
        header_note = (
            f'# Compression: {full_chars} body chars (~{approx_full_tok} tok)'
            f' -> {len(body)} digest chars (~{approx_out_tok} tok, '
            f'{tok_ratio:.1f}% tok, {ratio:.1f}% chars)\n'
        )
        out = header_note + body
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f'{path.stem}.{self._profile}.txt'
            out_path.write_text(out, encoding='utf-8')
            print(f'Saved digest cache: {out_path}')
        return out

    @staticmethod
    def _update_pool(pool: int, base: int, used_dim: int) -> int:
        """Roll unused budget forward without starving later dimensions."""
        if base - used_dim >= 0:
            return min(base, pool + (base - used_dim))
        return pool - min(pool, used_dim - base)

    @staticmethod
    def _score_chunk(ch: digest_sec.Chunk, pats: list[tuple],
                     dim: str) -> float:
        """Score a passage for one evidence dimension."""
        raw = ch.text
        low = raw.lower()
        score = 0.0
        hits = 0
        for rx, w in pats:
            n = len(rx.findall(raw))
            if n:
                score += w * min(n, 3)
                hits += 1
        if hits == 0:
            return 0.0
        if len(re.findall(r'\[\d+(?:[,\-\u2013]\s*\d+)*\]', raw)) >= 5:
            score *= 0.45
        if 'Table' in raw and ('=' in raw or re.search(r'\d\.\d', raw)):
            score += 1.5
        if dim in ('parameters', 'main_results', 'optim_hyper'):
            digits = sum(c.isdigit() for c in raw)
            if digits / max(len(raw), 1) > 0.10:
                score += 2.0
        if 'equation' in low or re.search(r'\(\d{1,2}\)\s*$', low, re.M):
            score += 1.0
        sname = ch.sec_label.lower()
        intro = any(k in sname for k in (
            'introduction', 'previous work', 'related work', '引言', '绪论',
        )) and not any(mk in sname for mk in ('method', '方法'))
        if intro:
            score *= 0.55
        elif any(k in sname for k in (
            'method', 'data', 'model', 'experiment', 'result',
            'conclusion', 'discussion', 'appendix', 'implement',
            'training', 'availability', '模型', '方法', '数据', '算例',
            '结果', '结论', '实验', '注意力',
        )):
            score *= 1.2
        return score

    @staticmethod
    def _select_passage(ch: digest_sec.Chunk, pats: list[tuple],
                        budget: int) -> str:
        """Keep best sentences/rows in original order within budget."""
        raw_lines = [l.strip() for l in ch.text.splitlines() if l.strip()]
        is_table = (
            len(raw_lines) >= 4
            and sum(len(l) for l in raw_lines) / len(raw_lines) < 85
        )
        if is_table:
            units = raw_lines
            joiner = '\n'
        else:
            flat = re.sub(r'\s+', ' ', ch.text).strip()
            units = re.split(r'(?<=[.!?。！？])\s*', flat)
            units = [u for u in units if u]
            joiner = ' '

        unit_scores = list()
        for u in units:
            sc = sum(w * min(len(rx.findall(u)), 2) for rx, w in pats)
            if re.search(r'\d\.\d|\d+\s*%', u):
                sc += 1.0
            unit_scores.append(sc)

        keep: set[int] = set()
        for i, sc in enumerate(unit_scores):
            if sc <= 0:
                continue
            keep.add(i)
            if i + 1 < len(units) and len(units[i + 1]) <= 240:
                nxt = units[i + 1]
                if is_table or nxt.lower().startswith(
                    ('where', 'here', 'with', 'and', 'in which')
                ):
                    keep.add(i + 1)

        ordered = sorted(keep)
        chosen: list[int] = list()
        total = 0
        for idx in sorted(ordered, key=lambda k: (-unit_scores[k], k)):
            cost = len(units[idx]) + (len(joiner) if chosen else 0)
            if total + cost > budget and chosen:
                continue
            if total + cost > budget * 1.25:
                continue
            chosen.append(idx)
            total += cost
        chosen.sort()
        out = joiner.join(units[i] for i in chosen).strip()
        return _trim_to_budget(out, budget) if out else ch.text[:budget]
