# -*- coding: utf-8 -*-
# Founded: 2026-12-22
# Modified: 2026-12-29
# @author yinlb
"""Layer-by-layer reading of local candidate texts or PDFs, minimal output.

Usage (Python 3.13; .txt needs stdlib only, PDF needs pypdf or pymupdf):
  python scripts/paper_reader.py index <papers-dir>
  python scripts/paper_reader.py outline <txt-or-pdf>
  python scripts/paper_reader.py find <txt-or-pdf> <regex>

`index` extracts each PDF to local cached text under the sibling `text/`
directory when given a `papers/` folder, and writes `index.json` into the
parent folder with page/chars, heading candidates and term counts. Read level 1
(outline/metadata) first; use `find` for only the passages needed for a
question.  Do not print whole documents.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
from pathlib import Path

HEADING = re.compile(
    r'^(?:\d+(?:\.\d+)*\s+)?[A-Z][A-Za-z0-9 ,:&()/\-]{2,79}$'
)
ZH_HEADING = re.compile(
    r'^(?:\d{1,2}(?:\.\d{1,2}){0,2}\s+)?'
    r'[\u4e00-\u9fff][\u4e00-\u9fffA-Za-z0-9\-]{1,30}$'
)
TERMS = [
    'pvod', 'photovoltaic', 'day-ahead', 'day ahead', 'rmse', 'mae',
    'nrmse', 'github', 'code availability', 'train', 'validation',
    'test', 'split', 'wrf', 'nwp',
]


def extract_pdf(pdf: Path) -> str:
    """Return page-delimited text using installed pypdf or pymupdf."""
    # Deferred optional imports: text-only commands stay stdlib-only, and
    # PDF extraction works with either pypdf or preinstalled pymupdf.
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError:
        PdfReader = None
    if PdfReader is not None:
        with contextlib.redirect_stderr(io.StringIO()):
            reader = PdfReader(str(pdf))
            pages = []
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ''
                pages.append(f'\n===== PAGE {number} =====\n{text}')
        return ''.join(pages)
    try:
        import pymupdf
    except ModuleNotFoundError as exc:
        raise ImportError(
            'PDF input requires pypdf (requirements.txt) or pymupdf '
            'installed in the active Python environment. Use the cached '
            '.txt file or select an environment that has one of them.'
        ) from exc
    pages = []
    with pymupdf.open(str(pdf)) as doc:
        for number, page in enumerate(doc, 1):
            text = page.get_text() or ''
            pages.append(f'\n===== PAGE {number} =====\n{text}')
    return ''.join(pages)


def text_path(path: Path) -> Path:
    """Return the cached text path for a PDF, or the input text path."""
    if path.suffix.lower() == '.pdf':
        parent = path.resolve().parent
        if parent.name == 'papers':
            return parent.parent / 'text' / path.with_suffix('.txt').name
        return path.with_suffix('.txt')
    return path


def ensure_text(path: Path) -> Path:
    """Extract only if text is missing or older than the PDF."""
    if path.suffix.lower() == '.txt':
        return path
    txt = text_path(path)
    txt.parent.mkdir(parents=True, exist_ok=True)
    if (not txt.exists()
            or txt.stat().st_mtime < path.stat().st_mtime):
        txt.write_text(extract_pdf(path), encoding='utf-8')
    return txt


def page_of(text: str, pos: int) -> int:
    """Return the page number containing a character offset."""
    return text.count('===== PAGE ', 0, pos) or 1


def _headings(text: str) -> list[dict]:
    """Find short heading-like lines and record their page."""
    out = []
    for number, page in enumerate(text.split('===== PAGE ')[1:], 1):
        for line in page.splitlines():
            clean = line.strip()
            if not clean or len(clean) > 80:
                continue
            if sum(c.isalpha() for c in clean) < 4:
                continue
            if 'conference paper' in clean.lower():
                continue
            numbered = re.match(r'^\d+(?:\.\d+)*\s+[A-Z\u4e00-\u9fff]', clean)
            if HEADING.match(clean) and (clean.isupper() or numbered):
                out.append({'page': number, 'line': clean})
            elif ZH_HEADING.match(clean) and len(clean) <= 32:
                if not clean.endswith(('。', '，', '、')):
                    out.append({'page': number, 'line': clean})
    return out[:60]


def index(folder: Path) -> None:
    """Extract all PDFs, write index.json and print one short table."""
    folder = folder.resolve()
    records = []
    for pdf in sorted(folder.glob('*.pdf')):
        txt = ensure_text(pdf)
        text = txt.read_text(encoding='utf-8')
        low = text.lower()
        heads = _headings(text)
        counts = {term: low.count(term) for term in TERMS}
        record = {
            'pdf': str(pdf.relative_to(folder.parent)),
            'txt': str(txt.relative_to(folder.parent)),
            'pages': text.count('===== PAGE '),
            'chars': len(text),
            'heading_candidates': heads[:18],
            'counts': counts,
        }
        records.append(record)
        print(
            f'{pdf.name:32s} pages={record["pages"]:3d} '
            f'chars={record["chars"]:6d} '
            f'PVOD={counts["pvod"]} code={counts["github"]}'
        )
    (folder.parent / 'index.json').write_text(
        json.dumps(records, ensure_ascii=False, indent=1),
        encoding='utf-8',
    )


def outline(path: Path, limit: int) -> None:
    """Print heading candidates with page numbers only."""
    text = ensure_text(path).read_text(encoding='utf-8')
    for item in _headings(text)[:limit]:
        print(f'p{item["page"]:>2}: {item["line"]}')


def find(path: Path, pattern: str, limit: int, chars: int) -> None:
    """Print short regex-hit snippets; never the whole text."""
    text = ensure_text(path).read_text(encoding='utf-8')
    hits = list(re.finditer(pattern, text, flags=re.I))
    print(f'{len(hits)} hits for {pattern!r}')
    for match in hits[:limit]:
        start = max(0, match.start() - chars // 2)
        stop = min(len(text), match.end() + chars // 2)
        snippet = re.sub(r'\s+', ' ', text[start:stop]).strip()
        print(f'[p{page_of(text, match.start())}] {snippet}')


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p_index = sub.add_parser('index')
    p_index.add_argument('folder', type=Path)
    p_outline = sub.add_parser('outline')
    p_outline.add_argument('path', type=Path)
    p_outline.add_argument('--max', type=int, default=30)
    p_find = sub.add_parser('find')
    p_find.add_argument('path', type=Path)
    p_find.add_argument('pattern')
    p_find.add_argument('--max', type=int, default=8)
    p_find.add_argument('--chars', type=int, default=280)
    args = parser.parse_args()
    if args.command == 'index':
        index(args.folder)
    elif args.command == 'outline':
        outline(args.path, args.max)
    elif args.command == 'find':
        find(args.path, args.pattern, args.max, args.chars)


if __name__ == '__main__':
    main()
