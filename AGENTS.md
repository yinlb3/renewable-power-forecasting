---
name: renewable-power-forecasting
description: Project guide for the public-data renewable power forecasting study.
---
# Project Agent Guide

> **Reference**: This document only records project-specific information.
> The user's global rules still apply. Detailed metric tables live in the
> subproject reports, and obsolete/withdrawn history lives in a single archive
> file (`ARCHIVE_cn.md`); do not duplicate full result tables here.

## 1. Context

- Repository: `renewable-power-forecasting` (public remote
  `https://github.com/yinlb3/renewable-power-forecasting`). `cluster_wind_power`
  is the historical name; do not rename folders yourself. License: MIT.
- Scope: public-data generation-side renewable power forecasting. Wind and PV
  share the repository but **never share protocols or result tables**.
  Ultra-short-term or new-dataset benchmarks go in new self-contained
  `projects/<subproject>/` folders **only on user request**.
- **Single-dataset boundary**: run prediction experiments **only on PVOD v5**
  in the current stage (PVOD v5 is a temporary stage dataset, not permanent
  scope). External candidate datasets are profiled for reference only; no model
  experiments on them without user request. Public data only; never commit raw
  data, prediction parquets/CSVs, publisher PDFs/full text, third-party code
  snapshots or credentials.
- **Monorepo layout**: `projects/` holds only self-contained subprojects (own
  README/report, config, scripts, baselines and literature). `core/` holds
  cross-project shared code; `scripts/` holds repository checks and general
  paper-reading tools. Root `ARCHIVE_cn.md` is the **only** consolidated file
  for abandoned/withdrawn experiment protocols and results (reference only,
  never cite as current results).
- Tech stack: Python `>=3.13,<3.14`, `requirements.txt`. Never install or change
  packages without explicit user authorization. Full CPU parallelism and GPU
  training (RTX 4080 SUPER 16 GB) are allowed; do not shrink training budgets.
- Subprojects and current mainlines:
  - `projects/pv_pvod_day_ahead/` (main report `report_cn.md`): primary protocol
    `business_day_ahead`, 16 h cutoff (previous month last day 08:00 BJT),
    **87 folds, 105,083 daytime rows, 317 target days**; sample rule
    `cosz > cos(85 deg)` and non-missing `y` with **no `persist.notna()` filter**.
    Seven valid models (`lgbm_full`, `lgbm_phys`, `lgbm_swdown`,
    `linear_sw_cosz`, `linear_swdown`, `nwp_direct`, `climatology`); primary
    `lgbm_full` 12.93%. Metric `nrmse_cap_pct` (daytime); ACC is auxiliary and
    never `100 - nrmse_cap_pct`. Business timing: target day `D` uses WRF run
    initialized `D-2` 12 UTC, used at `D-1` 08:00 BJT (lead 28–51.75 h).
  - `projects/llm_short_term_pv/` (`research_plan_cn.md`):
    **Withdrawn 7-day line (2026-12-31, reference only — never cite)**:
    PVOD 7-day inputs concatenated 7 different daily-ahead WRF runs, which is
    not a single-run operational 7-day forecast. All 7-day v2 results
    (including `12.098%`), caches, `results_cn.md` and `论文_v1`–`论文_v3`
    drafts were archived outside Git with originals recycled on 2026-12-31
    (see §7 and §8). Historical LoRA `L0` hyperparameters (`r=8`, `alpha=8`,
    `lora_dropout=0`, `wd=0`) remain the reference starting point only.

## 2. Commands

Run from repository root in an activated environment (never hardcode interpreter
paths):

```bash
python -X utf8 scripts/repo_check.py
python -X utf8 projects/pv_pvod_day_ahead/prepare_data.py --zip <zip-path>
python -X utf8 projects/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 projects/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 projects/pv_pvod_day_ahead/pvod_plot.py --report-dir projects/pv_pvod_day_ahead/reports/business_day_ahead --valid-only
python -X utf8 projects/llm_short_term_pv/run_demo.py --lint-only
python -X utf8 projects/llm_short_term_pv/run_exp.py --check-plan
python -X utf8 projects/llm_short_term_pv/run_v2.py --protocol per_station --run-dir <new-run-dir>
python -X utf8 projects/llm_short_term_pv/lora_ablation.py --run-dir <new-lora-abl-dir>
python -X utf8 projects/llm_short_term_pv/reports/audit/verify_v2_run.py --run-dir projects/llm_short_term_pv/reports/runs/v2_main_s20261222
python -X utf8 projects/llm_short_term_pv/reports/audit/stage2_check.py
python -X utf8 scripts/paper_reader.py outline <txt-or-pdf>
```

## 3. Testing and verification

- CI `.github/workflows/repo_checks.yml` runs `scripts/repo_check.py` in a clean
  checkout: forbidden artifacts check, Python AST/UTF-8/no-BOM/drive-path/length
  checks, JSON parse checks, and Markdown relative-link checks. **Markdown
  links in tracked `.md` files must resolve to tracked files, not merely files
  present locally** (untracked local `reports/` files will fail CI links).
- After editing scripts or docs, run `scripts/repo_check.py` and `--help` on
  edited CLI scripts. Never let any script overwrite existing run/stage output
  directories (stage scripts require a **new** `--out-dir`).

## 4. Code style and terminology

- Project-owned new Python files: stem <=20 chars, UTF-8 no BOM, <=80 columns,
  header `# -*- coding: utf-8 -*-`, `# Founded:`, `# Modified:`,
  `# @author yinlb`; helpers other than `main()` start with `_`; comments,
  prints and exceptions in English. Configs use explicit YAML keys, no silent
  `.get` defaults, paths relative to repository root. Never hardcode personal
  drive-letter paths in tracked code or docs.
- Keep float64 metric formulas and seed 20261222 unless the user agrees to a
  metric change >0.1% relative. Numerical changes from refactoring <=0.1% are
  acceptable.
- Terminology (Chinese and English): use "variant"/"变体"/"实验组" (never "arm"/
  "臂"); use formal terms "运行/执行" (not "跑"), "试运行/可行性验证" (not "冒烟"
  or "smoke" as prose), "无显著差异" (not "打平"), "固定" (not "锁死/钉住"),
  "模型规模" (not "档位"). Keep code identifiers and paths unchanged.
- **出力 / 日前 terminology (mandatory, follows `论文_v3` style)**: in Chinese
  manuscripts/prose/abstracts/titles/captions write **"出力"**, never generic
  "功率" (only exceptions: fixed technical names such as 逆变器额定功率 and
  verbatim published titles such as GB/T 40607—2021 《调度侧风电或光伏功率预测
  系统技术要求》; SI unit `MW` and capacity `装机容量` stay unchanged). For the
  LLM PV task write **"日前预测" / "日前出力预测"**, never "短期预测". Accuracy
  symbol η is written "准确率 η" and PVOD is "公共光伏出力数据集"; English uses
  `Photovoltaic Output Forecasting` / `power output` to match.

## 5. Git workflow

- Never commit or push without explicit user authorization; commit messages
  require prior user review. Never use `git add -A`; stage only explicit paths.
- **`reports/` tracking policy**: `.gitignore` has `**/reports/` so **new files
  under any `reports/` directory are ignored and stay local**. Current primary
  summary CSV/JSON files already in Git remain tracked. Because already-tracked
  files are still tracked even when ignored by directory rules, avoid
  `git add -u` if you do not want modifications to old tracked summaries.
- Never commit PDFs, Office files, wheels/archives, logs, `.npz` caches, `.pt`
  weights or per-sample prediction tables.

## 6. Boundaries and invariants (Always / Ask / Never)

- **Never cite**:
  - Withdrawn 0 h leakage diagnostics `main` / `sensitivity` (removed from Git
    tracking; notes in `ARCHIVE_cn.md`) or legacy 0 h `pilot` outputs.
  - Old 104,500/98,263-row frames (`embargo3` 98,263-row table, old DLinear and
    `persist48`/gate tweaks) mixed with the current 105,083-row table. Valid
    72 h sensitivity is `embargo3_n105083` (83 folds, 98,846 rows).
  - Withdrawn `persist` models (`persistence`, `linear_sw_persist`,
    `linear_sw_cosz_persist`, `lgbm_persist`, `lgbm_resid`). Persson GBRT is a
    1–6 h task with lagged power and unavailable cloud NWP fields — **not** a
    day-ahead baseline.
  - LLM first-round 5-seed results (`d_model=64`, `cache_norm=none`, `lr=5e-4`)
    or the deprecated `unified_center_l2` single-seed run as current results.
- **Baseline classification**: XGBoost, RF, DLinear, PatchTST, CrossVar and
  similar general models are method controls / in-house implementations (not
  field-paper baselines and not official Time-LLM/PatchTST reproductions).
  In-house `time_llm` has no pretrained LLM and is removed from the LLM paper.
  Domain field adaptations in PVOD are AnEn (14.34%), Larson OLS (14.24%) and an
  adapted physical chain (19.05%, partial adaptation); Cross-Unet includes
  history inputs and must be reported separately. `f_phys_ctx` (12.75%) is an
  improvement candidate, **not** promoted to the 7-model primary table.
- **Ask first**: another full 87-fold run; changing the 105,083-row frame, the
  seven valid models, the 7-model primary table or `f_phys_ctx` promotion; any
  metric change >0.1%; external dataset model experiments; new subprojects.
- **Local-only dependencies**: MATNet scripts need local
  `projects/pv_pvod_day_ahead/local_src/MATNet_src/model_core.py`; author case
  uses local `local_src/vendor/` (never redistribute); PVOD author 2021 case is
  a toy reproduction (`author_case/README.md`), not a benchmark. Dataset
  compliance: never bypass captcha/403 on DKASC or SOLETE.

## 7. Milestones

- Completed:
  - 2026-12-23: Removed `persist` leakage filter; primary rerun on 105,083 rows.
  - 2026-12-31: First-round LLM 5-seed protocol abandoned in favor of v2 unified
    protocol and LoRA main model; Time-LLM removed from the paper.
  - 2026-12-31: Repository consolidation — single history archive
    `ARCHIVE_cn.md`, obsolete/withdrawn summary files untracked from Git
    (kept locally), obsolete configs/scripts removed, `**/reports/` ignored.
- In Progress:
  - `llm_short_term_pv` revision on PVOD **1-day** horizon following NC
    (Zhang et al. 2026, Cross-Unet) data-window rules extended to all 10
    stations with cross-station shared modeling (power `P/C` per-unit,
    train-only shared weather scaler, drop windows with missing timestamps,
    unified calendar 80/10/10 cuts, daily 00:00 BJT issue, single seed).
    Withdrawn 7-day runs/drafts are archived **outside the repository**
    (sibling folder `rpf_local_archive/`, never in Git) with originals in the
    Windows Recycle Bin; never cite `12.098%` or 7-day results as current.
- Todo: Await user decision on committing/pushing repository changes.

## 8. Experiment-discussion sync and rerun/resume rules

- **Experiment-discussion sync (interleaved workflow)**:
  - GPU training runs in isolated background subprocesses and does not
    consume chat tokens. While training runs, continue parallel discussion
    and non-GPU work (analysis, table/plot scripts, verification, manuscript
    drafting) instead of blocking the conversation or tight polling loops.
  - User messages are often interjections mid-task: answering a new message
    **never cancels unfinished earlier tasks or pending reasoning**. Merge
    unfinished prior items with the new request into one persistent backlog
    (local working copy `.workbuddy/goal/merged_backlog.md`, never committed)
    and advance both under the goal-timeline / unattended mode (no proactive
    questions or permission requests during unattended runs).
  - Watch background task notifications and live logs actively. On a real
    failure, fix root cause and rerun cleanly (fail-fast over silent partial
    batches). Verify live process state before reacting to a notification,
    because stopped/replaced old tasks also emit exit-code notifications.
- **Rerun vs resume rules (no luck-based mixing)**:
  - **No rerun needed**: changes that do not alter model inputs, weights,
    training math or evaluation data (summary/table generation, display
    labels, bootstrap/verification scripts, dashboard progress display,
    plotting, manuscript text) are applied in place or in parallel on saved
    predictions/metadata without touching running training.
  - **Resume allowed**: after interruption under an **unchanged** config and
    frozen code version, restart the queue and skip completed variants only
    when prediction/metric files **and model files** exist and pass model
    reload checks. A variant interrupted mid-training restarts from scratch
    unless a full optimizer/scheduler checkpoint was explicitly saved and
    verified. Each new config writes to a **fresh** output directory so stale
    files from older configs can never be picked up by skip checks.
  - **Mandatory full rerun (never warm-start, never mix in one table)**:
    any change to prompt text, prompt thresholds or token budget, input
    features, window length or split dates, missing-data handling, model
    architecture, fusion mode, LoRA rank/alpha/targets or loss function.
    Discard partial runs from the old config; do not continue training from
    their weights and do not mix old-config and new-config predictions in
    the same comparison or paired significance test.
  - **Freeze training code during a live queue**: because the queue spawns
    fresh Python subprocesses per variant, do **not** edit shared training,
    model or dataset code on disk while the queue is running (later variants
    would load a different code version into the same table). Edit only
    separate summary/plot/verification/manuscript files until the queue ends,
    or stop the queue cleanly and restart after the planned code change.

Last Updated: 2026-12-31
