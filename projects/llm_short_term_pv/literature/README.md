# LLM Power Forecasting Literature Materials

This directory holds local paper PDFs (Git-ignored), metadata catalogs, and
reading notes for `projects/llm_short_term_pv`.

- Current single authoritative research plan (Chinese):
  [research_plan_cn.md](../research_plan_cn.md)
- Positioning note: reading notes record mechanisms and evidence from papers;
  the proposed method is positioned as a problem-driven independent method,
  not as an incremental modification of any single paper.

- Chinese reading-note index and manual PDF download URLs:
  [阅读笔记索引与下载清单_cn.md](阅读笔记索引与下载清单_cn.md)
- Main paper deep-reading note:
  [reading_notes/ge-2025-cov-time-llm.md](reading_notes/ge-2025-cov-time-llm.md)
- Skim notes (title/keywords/abstract only, never full text):
  - [reading_notes/skim-zh-pku.md](reading_notes/skim-zh-pku.md)
  - [reading_notes/skim-en-sci.md](reading_notes/skim-en-sci.md)
  - [reading_notes/skim-llm-methods.md](reading_notes/skim-llm-methods.md)
  - [reading_notes/skim-nwp-strategy.md](reading_notes/skim-nwp-strategy.md) (supplementary NWP multi-step & 7d-context note: 15 abstract-level entries)
  - [reading_notes/skim-tsfm-2026.md](reading_notes/skim-tsfm-2026.md) (2025-2026 frontier TSFM & covariate adaptation scan: 11 abstract-level entries)
- Curated machine-readable catalog:
  `catalog/enriched_catalog.json` (92 entries, metadata and abstracts only)

## Local-only boundaries

- `papers/` PDFs and extracted full-text `.txt` files stay local and are never
  committed. Skim papers were not read even when their PDF was downloaded.
- Third-party publisher platforms returning 403/412/timeout or HTTP 429 were
  circuit-broken immediately with zero retries; blocked items are listed for
  manual browser download in the Chinese index above.

## Author

- **Author**: yinlb (yinlb3@foxmail.com)
- Last Updated: 2026-12-29
