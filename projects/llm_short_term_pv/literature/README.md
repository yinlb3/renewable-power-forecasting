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
- 2026-12-30 prompt/anisotropy/baseline notes (14 notes under `reading_notes/`, with 6 PV-side partner notes linked across projects): [reading_notes/tan-2024-llm-ablation.md](reading_notes/tan-2024-llm-ablation.md), [reading_notes/zheng-2025-modality-alignment.md](reading_notes/zheng-2025-modality-alignment.md), [reading_notes/williams-2025-context-is-key.md](reading_notes/williams-2025-context-is-key.md), [reading_notes/jin-2024-time-llm-pap.md](reading_notes/jin-2024-time-llm-pap.md), [reading_notes/xue-2023-promptcast.md](reading_notes/xue-2023-promptcast.md), [reading_notes/liu-2026-solar-time-llm-code.md](reading_notes/liu-2026-solar-time-llm-code.md), [reading_notes/su-2021-bert-whitening.md](reading_notes/su-2021-bert-whitening.md), [reading_notes/timkey-2021-rogue-dimensions.md](reading_notes/timkey-2021-rogue-dimensions.md), [reading_notes/ethayarajh-2019-anisotropy.md](reading_notes/ethayarajh-2019-anisotropy.md), [reading_notes/gao-2021-simcse-anisotropy.md](reading_notes/gao-2021-simcse-anisotropy.md), [reading_notes/rahimi-2007-random-features.md](reading_notes/rahimi-2007-random-features.md), [reading_notes/perez-2018-film-conditioning.md](reading_notes/perez-2018-film-conditioning.md), [reading_notes/ma-2026-pllm-token-prompt.md](reading_notes/ma-2026-pllm-token-prompt.md), [reading_notes/qiao-2026-qwen-pruning-freeze.md](reading_notes/qiao-2026-qwen-pruning-freeze.md)
- Machine-readable asset registry (single-copy paths, SHA256, licenses, download URLs):
  `catalog/literature_assets_20261230.json`; GitHub reference list: `catalog/github_refs_20261230.json`;
  local text-cache metadata index: `index.json` (this directory only, never overrides the PVOD `index.json`).
- Curated machine-readable catalog:
  `catalog/enriched_catalog.json` (92 entries, metadata and abstracts only)

## Local-only boundaries

- `papers/` PDFs and extracted full-text `.txt` files stay local and are never
  committed. Skim papers were not read even when their PDF was downloaded.
- Cross-project single-asset reuse (added 2026-12-30): PDFs that already exist in another local checkout are referenced in place by local path and never copied here; see the 2026-12-30 section below and `catalog/literature_assets_20261230.json`.
- Third-party publisher platforms returning 403/412/timeout or HTTP 429 were
  circuit-broken immediately with zero retries; blocked items are listed for
  manual browser download in the Chinese index above.

## 2026-12-30 新增分类笔记与跨方向共享资产规则

本次针对提示词做法、句向量各向异性/白化、预训练有效性消融与反事实上下文控制，
完成一轮**本地全文 PDF + 官方源码快照**核查，并按两个方向分别记笔记：

- **LLM 提示与表征方向**（本目录 `reading_notes/`）：
  - 预训练与模块贡献归因：[tan-2024-llm-ablation.md](reading_notes/tan-2024-llm-ablation.md)、[zheng-2025-modality-alignment.md](reading_notes/zheng-2025-modality-alignment.md)、[williams-2025-context-is-key.md](reading_notes/williams-2025-context-is-key.md)；
  - PaP 与提示范式源码核对：[jin-2024-time-llm-pap.md](reading_notes/jin-2024-time-llm-pap.md)、[xue-2023-promptcast.md](reading_notes/xue-2023-promptcast.md)、[liu-2026-solar-time-llm-code.md](reading_notes/liu-2026-solar-time-llm-code.md)（代码+摘要级，未读出版社 PDF）；
  - 各向异性与后处理：[su-2021-bert-whitening.md](reading_notes/su-2021-bert-whitening.md)、[timkey-2021-rogue-dimensions.md](reading_notes/timkey-2021-rogue-dimensions.md)、[ethayarajh2019-anisotropy.md](reading_notes/ethayarajh-2019-anisotropy.md)、[gao-2021-simcse-anisotropy.md](reading_notes/gao-2021-simcse-anisotropy.md)、[rahimi-2007-random-features.md](reading_notes/rahimi-2007-random-features.md)；
  - 条件融合与参数高效冻结：[perez-2018-film-conditioning.md](reading_notes/perez-2018-film-conditioning.md)、[ma-2026-pllm-token-prompt.md](reading_notes/ma-2026-pllm-token-prompt.md)、[qiao-2026-qwen-pruning-freeze.md](reading_notes/qiao-2026-qwen-pruning-freeze.md)。
- **光伏业务与工程评估方向**（`projects/pv_pvod_day_ahead/literature/reading_notes/`）的独立视角笔记共 6 篇，
  与上述同篇论文通过相对 Markdown 链接互相关联（Tan、Time-LLM、马敏涵、乔骥各两篇独立视角笔记；
  PatchTST 基线规范一篇；葛彦硕 COV-Time-LLM 基线输入视角一篇并链接既有精读笔记 `ge-2025-cov-time-llm.md`）。

**单份资产、双向笔记纪律（以后新增文献统一遵守）**：

1. **原稿不重复落盘**：本机其他工作区已有的 PDF（如旁工作区的 `id78_tan.pdf`、`id76_jin.pdf`、
   `id77_xue.pdf`、`id79_williams.pdf` 以及 PVOD 的 31 篇 PDF）一律按绝对/本地路径**原地引用**，
   不复制、不重新下载到本目录。当前 `main` 工作区本地未重复存放这批 PDF。
2. **文本与切片只存一份**：对原本缺少文本缓存的 7 篇本地 PDF，只抽取一份 `.txt` 到本目录已被 Git 忽略的
   `text/`；对 ar5iv HTML 源，原文 `.html` 与清洗 `.txt` 也只存一份于 `text/`。每个正文缓存只生成一份
   主维度（`zh_llm` 或 PatchTST `deep`）证据切片，统一放在仓库根已忽略的 `cache/paper_digests/`。
   其他维度需要细节时直接用 `scripts/paper_reader.py find <该 txt> <关键词>` 回查，不生成第二套切片。
3. **图片/代码快照不重复**：GitHub 参考仓库统一放在根目录已忽略的 `cache/ref_code/`（浅克隆/稀疏代码快照
   或单文件源码；不拉数据集与权重），仓库自带图随该快照只保留一份；阅读笔记中用代码路径引用，不再导出第二份图片。
4. **索引与链接纪律**：一篇一条的机器可读资产总表在 `catalog/literature_assets_20261230.json`（含 SHA256、
   唯一 PDF/txt/切片路径、双向笔记路径、许可证与待下载 PDF URL）；GitHub 参考清单在
   `catalog/github_refs_20261230.json`；本地文本缓存元数据索引在本目录 `index.json`（不覆盖 PVOD 的 `index.json`）。
   **Git 忽略的 PDF/txt/切片/图/代码路径在笔记中只写行内反引号代码，不写 Markdown `[]()` 链接**，
   以免干净 CI 检出时 `scripts/repo_check.py` 误判死链。
5. **阅读层级如实标注**：区分 `full_pdf_local`（本地全文 PDF）、`ar5iv_html_partial_*`（HTML 前 100 KB，
   笔记写明覆盖到的章节号）、`code_and_abstract_no_pdf`（仅代码与摘要）与 `official_abstract_only`
   （Rahimi 2007 仅官方摘要）；无 LICENSE 的 GitHub 仓库只本地阅读参考，源码不复制进本 MIT 项目。

## Author

- **Author**: yinlb (yinlb3@foxmail.com)
- Last Updated: 2026-12-30
