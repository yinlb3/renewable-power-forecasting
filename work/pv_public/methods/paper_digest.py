# -*- coding: utf-8 -*-
# Founded: 2026-12-23
# Modified: 2026-12-23
# @author yinlb
"""CLI entry for experiment-oriented paper evidence digesting.

Thin orchestration layer; logic lives in sibling modules:
  digest_cfg.py  -> profile dimensions, regex weights and thresholds
  digest_doc.py  -> PaperDoc text loading, cleaning and page tracking
  digest_sec.py  -> SectionParser, Section/Chunk models and chunking
  digest_pick.py -> EvidencePicker dimension scoring and selection

Usage from repo root (.txt input needs stdlib only; PDF uses paper_reader
cache):
  python -X utf8 work/pv_public/methods/paper_digest.py sections <path>
  python -X utf8 work/pv_public/methods/paper_digest.py digest <path> \
      --profile deep
  python -X utf8 work/pv_public/methods/paper_digest.py read <path> \
      --page 4-5 --max-chars 9000
  python -X utf8 work/pv_public/methods/paper_digest.py read <path> \
      --match "^3.4" --max-chars 9000

Cached digests go to refs/text/_digests/ (git-ignored) by default so
follow-up checks read cached files instead of re-running extraction.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import digest_doc
import digest_pick
import digest_sec

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = ROOT / 'refs' / 'text' / '_digests'


def _fmt_pages(p_start: int, p_end: int) -> str:
    """Format page span for CLI output."""
    return f'p{p_start}' if p_start == p_end else f'p{p_start}-{p_end}'


def _print_sections(doc: digest_doc.PaperDoc) -> None:
    """Print detected sections with indentation and page ranges."""
    secs = digest_sec.SectionParser().parse(doc)
    for s in secs:
        tag = 'REF' if s.is_ref else f'L{s.level}'
        indent = '  ' * (s.level - 1)
        print(f'{s.sid:2d} [{tag}] {_fmt_pages(s.p_start, s.p_end):9s} '
              f'{indent}{s.label}')


def _read_by_match(path: Path, doc: digest_doc.PaperDoc, match: str,
                   max_chars: int) -> str:
    """Read matching non-reference sections including child subsections."""
    text = doc.text()
    secs = digest_sec.SectionParser().parse(doc)
    rx = re.compile(match, re.I)
    picked = [s for s in secs if not s.is_ref and rx.search(s.label)]
    if not picked:
        avail = ', '.join(s.label for s in secs if not s.is_ref)
        return f'No section matched {match!r}. Available: {avail}\n'
    out: list[str] = list()
    budget = max_chars
    for s in picked:
        body = doc.strip_tags(text[s.start:s.end]).strip()
        head = f'\n===== {s.label} [{_fmt_pages(s.p_start, s.p_end)}] =====\n'
        if budget <= len(head) + 100:
            break
        part = body[:max(100, budget - len(head))]
        out.append(head + part)
        budget -= len(head) + len(part)
    return (f'# Selected {len(picked)} section(s)\n'
            + '\n'.join(out) + '\n')


def _read_by_page(doc: digest_doc.PaperDoc, spec: str,
                  max_chars: int) -> str:
    """Read PDF pages by range such as '4-5' or '4,7-8'."""
    pages = dict(doc.pages())
    wanted: list[int] = list()
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-', 1)
            wanted.extend(range(int(a), int(b) + 1))
        elif part:
            wanted.append(int(part))
    out: list[str] = list()
    budget = max_chars
    for pno in wanted:
        if pno not in pages:
            continue
        body = pages[pno]
        head = f'\n===== PAGE {pno} =====\n'
        allow = max(0, budget - len(head))
        out.append(head + body[:allow])
        budget -= len(head) + min(len(body), allow)
        if budget <= 300:
            break
    return f'# Selected pages {spec}\n' + '\n'.join(out) + '\n'


def main() -> None:
    """Parse CLI arguments and dispatch subcommands."""
    parser = argparse.ArgumentParser(
        description='Extract compact experiment evidence from local papers.',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p_sec = sub.add_parser('sections', help='List detected sections')
    p_sec.add_argument('path', type=Path)

    p_dig = sub.add_parser('digest', help='Build evidence digest')
    p_dig.add_argument('path', type=Path)
    p_dig.add_argument('--profile', choices=('baseline', 'deep', 'spec'),
                       default='baseline')
    p_dig.add_argument('--max-chars', type=int, default=15000)
    p_dig.add_argument('--out-dir', type=Path, default=DEFAULT_CACHE,
                       help='Cache dir for digest txt; pass "" to disable')

    p_read = sub.add_parser('read', help='Read matched sections or pages')
    p_read.add_argument('path', type=Path)
    p_read.add_argument('--match', default='')
    p_read.add_argument('--page', default='')
    p_read.add_argument('--max-chars', type=int, default=12000)

    args = parser.parse_args()
    path = args.path.resolve()
    doc = digest_doc.PaperDoc(path)

    if args.command == 'sections':
        _print_sections(doc)
    elif args.command == 'digest':
        out_dir = (
            args.out_dir if str(args.out_dir) not in ('', '.') else None
        )
        secs = digest_sec.SectionParser().parse(doc)
        chunks = digest_sec.make_chunks(secs, doc)
        picker = digest_pick.EvidencePicker(args.profile)
        print(picker.build(path, doc, secs, chunks, args.max_chars, out_dir))
    elif args.command == 'read':
        if args.page:
            print(_read_by_page(doc, args.page, args.max_chars))
        elif args.match:
            print(_read_by_match(path, doc, args.match, args.max_chars))
        else:
            raise SystemExit('read requires --match or --page')


if __name__ == '__main__':
    sys.exit(main())
