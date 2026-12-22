---
name: cluster_wind_power
description: Project guide for the public-data renewable power forecasting study.
---
# Project Agent Guide

This file records only project-specific facts. The user's global rules still
apply.

## 1. Scope and agreed design

- Repository: `renewable-power-forecasting` (public). `cluster_wind_power` is
  the historical local folder/remote name; do not rename the folder yourself.
- Scope: public-data renewable power forecasting for the generation side.
  The current mainline is short-term/day-ahead; ultra-short-term will be an
  independent case and protocol later. Wind and PV share the repository but
  never share protocols or result tables.
- **PVOD v5 is the temporary dataset for the current stage, not the
  permanent scope of the repository.** Later cases may use other public
  datasets (PVDAQ, SOLETE, DKASC, ...); observational-only data need
  contemporaneous NWP forecasts. Use public data only; private local data
  and derivatives must never be committed or uploaded.
- Agreed but not yet migrated layout: `core/` for self-written shared
  evaluation (`metrics`, `bootstrap`, `folds`) and `cases/<case_name>/` for
  self-contained cases (planned example `cases/pv_pvod_day_ahead/`; future
  `cases/pv_pvod_ultra_short_term/`, `cases/wind_<dataset>/`). The first
  commit keeps the existing `work/pv_public/` layout; do not migrate or
  write `core/` without a user request.
- Code license: MIT. PVOD data: CC BY 4.0 (Yao et al., Solar Energy 2021).
  Third-party source snapshots, McClear CSVs, publisher PDFs/full text,
  data and prediction files stay local; they are not bundled in Git.

## 2. Current research state

- Primary protocol `business_day_ahead`: training cutoff at month start
  minus 16 h (previous month last day 08:00 BJT), per-station-month folds.
  Current frame: **87 folds, 105,083 daytime samples, 317 target days,
  training days 31-335**. Sample rule: `cosz > cos(85 deg)`, non-missing
  `y`, finite model features; **no `persist.notna()` filter**.
- Seven valid models: `lgbm_full`, `lgbm_phys`, `lgbm_swdown`,
  `linear_sw_cosz`, `linear_swdown`, `nwp_direct`, `climatology`.
  `lgbm_full` has 14 features (7 NWP + 5 time/geometry + `cs_index` +
  `temp_cell`). Withdrawn and no longer trained/reported:
  `persistence`, `linear_sw_persist`, `linear_sw_cosz_persist`,
  `lgbm_persist`, `lgbm_resid`.
- Main metric: `nrmse_cap_pct = 100 * sqrt(mean(((y - yhat) / cap_mw)^2))`
  on daytime rows. CIs: 2,000 calendar-day block-bootstrap resamples (same
  day across stations), seed 20261222. Daytime station-day ACC is an
  auxiliary metric, never `100 - nrmse_cap_pct`.
- Current primary result: `lgbm_full` 12.93% (95% CI 12.45-13.41); all
  seven values are in `work/pv_public/reports/business_day_ahead/summary.json`
  and `docs/pv_forecast_cn.md`.
- **Old frame (104,500 rows) is historical only.** `embargo3` (83 folds,
  98,263 rows, 286 days), generic method controls and exploratory tweaks
  were not rerun in the 105,083-row frame; never mix them with the current
  primary table. `reports/main/` and `reports/sensitivity/` are withdrawn
  leakage diagnostics (old `main` had a 0 h buffer); never cite them.
- No field-paper baseline has been reproduced yet; selecting and reproducing
  one is the first priority. Generic ML/time-series models (XGBoost, RF,
  DLinear, PatchTST, ...) are method controls only. `persist48`, training-day
  gates and similar custom changes are post-hoc exploratory only.
- Business timing: target day `D` uses the WRF run initialized at `D-2`
  12 UTC (`D-2` 20:00 BJT), which arrives around `D-1` 02:00 BJT and is used
  at `D-1` 08:00-09:00 BJT for the whole day `D`. This is day-ahead at the
  business use time; initialization lead is 28-51.75 h (official window
  +28 to +54 h). Feature legality is judged at `D-1` 08:00 BJT:
  `t-24h` power is not yet observed for most daytime targets (withdrawn);
  `t-48h` power is legal but exploratory only.
- Tech stack: Python `>=3.13,<3.14`; `requirements.txt`; CPU only, at most
  8 threads, never CUDA; never install/change packages or environments.
  `work/pv_public/vendor/` holds local patched pvlib/pysolar/pytz for the
  author case only (Git-ignored, never redistributed).
- The PVOD 2021 author case is a "toy example"; exact reproduction and the
  audit of its date/tilt/unit/QC issues are in
  `work/pv_public/author_rep/README.md`. It is not a forecasting benchmark.

## 3. Layout

- `docs/pv_forecast_cn.md`: the single main report (design, protocol,
  results, limits).
- `docs/pv_forecasting_reviews_2024_2026_cn.md`: domain literature.
- `work/pv_public/scripts/`: data preparation, forecast, lead, plot, check.
- `work/pv_public/methods/`: method-control and paper-reading tools.
- `work/pv_public/author_rep/`: author-case reproduction and audit.
- `work/pv_public/reports/`: small summary CSV/JSON (tracked); predictions
  and data stay local.
- `refs/`: metadata/notes/figures tracked; PDFs, full text and third-party
  snapshots ignored. Local-only ignored trees: `work/pv_public/vendor/`,
  `refs/PVODataset_repo/`, `work/pv_public/methods/zju_pv_power/`,
  `work/pv_public/methods/ltsf_linear_repo/`.

## 4. Commands

```bash
python -X utf8 work/pv_public/scripts/repo_check.py
python -X utf8 work/pv_public/scripts/prepare_data.py --zip <zip-path>
python -X utf8 work/pv_public/scripts/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 work/pv_public/scripts/pvod_lead.py
python -X utf8 work/pv_public/scripts/pvod_plot.py --report-dir work/pv_public/reports/business_day_ahead --valid-only
python -X utf8 work/pv_public/author_rep/run_cases.py
python -X utf8 work/pv_public/methods/paper_reader.py outline <txt-or-pdf>
```

- Use an activated environment; never hardcode interpreter paths.
- Long runs: progress every 10 folds or 5-10%, small smoke slice first.
- After script/doc edits run `repo_check.py` and `--help` on edited CLIs.
- `pvod_lead.py` and `embargo3` were not rerun on the current frame.

## 5. Editing and Git

- Read a file before editing; use the client edit tools, not shell
  redirection. Keep comments/print/exceptions in English. New Python files:
  filename stem <=20 chars, UTF-8 no BOM, 80-col limit, file header
  `# -*- coding: utf-8 -*-`, `# Founded:`, `# Modified:`, `# @author yinlb`.
  Helpers other than `main()` start with `_`; no `sys.path` insertion;
  thresholds/paths live in `work/pv_public/config.yaml` (explicit keys, no
  silent `.get`). Keep float64 metric formulas and seed 20261222 unless the
  user agrees to a change affecting metrics by >0.1% relative.
- Do not commit or push unless the user explicitly asks. No `git add -A`.
  Conventional Commits: lowercase type, English imperative subject <=72
  chars; give a Chinese translation when drafting a message.
- The target remote is the public
  `https://github.com/yinlb3/renewable-power-forecasting`; use a fresh
  clean history. Never push the legacy `cluster_wind_power` history.
  Visibility changes, history rewriting, deleting a remote or force push
  need explicit user action/authorization.
- Ask before: another full 87-fold run; changing the 105,083-row frame or
  the seven valid models; any metric change >0.1% relative.
- Never commit private data, publisher PDFs/full text, raw/processed data,
  prediction tables, wheels/archives, logs or third-party snapshots.
  Never present withdrawn models, old-frame method controls or generic ML
  controls as current primary results or field baselines.

## 6. Milestones

- 2026-12-22: PVOD validation, lead-timing correction, primary protocol
  naming, method controls and author-case audit.
- 2026-12-23: Restored MIT; removed `persist` lag filter and withdrawn
  models from the primary script; reran primary on 105,083 rows; excluded
  third-party snapshots; consolidated documentation.

Last Updated: 2026-12-23
