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
- Migrated code layout (2026-12-24): `core/` holds self-written shared
  evaluation (`metrics`, `bootstrap`, `folds`); `cases/pv_pvod_day_ahead/`
  holds PVOD day-ahead scripts and its canonical `config.yaml`. Legacy
  `work/pv_public/scripts/` wrappers remain for compatibility; data,
  reports and logs stay under `work/pv_public/`. Future cases go in
  `cases/<case_name>/` (e.g. `cases/pv_pvod_ultra_short_term/`,
  `cases/wind_<dataset>/`) only on user request.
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
  98,263 rows, 286 days), DLinear and exploratory tweaks (p48, gates) were
  not rerun in the 105,083-row frame; never mix them with the current
  primary table. The new 72 h sensitivity `embargo3_n105083` (83 folds,
  98,846 rows, 286 days; same-subset `lgbm_full` 12.59% vs 12.48%) and
  `pvod_lead.py` were rerun on 2026-12-24 in `reports/embargo3_n105083/`
  and `reports/lead_analysis/`. XGBoost, Random Forest (3 seeds, mean-pred
  14.07% / 13.77%) and OLS14 (17.73%) were rerun on 105,083 rows as method
  controls only in `reports/method_controls_105083/` (never call them
  field baselines). Cross-Unet business-window adaptation (with history
  inputs, separate table only) is 14.13% (13.61-14.63) in
  `reports/cross_unet_business_day_ahead/`. `reports/main/` and
  `reports/sensitivity/` are withdrawn leakage diagnostics; never cite.
- Unified-protocol domain baselines (2026-12-23): AnEn 14.34% (95% CI
  13.88-14.83); Larson 2016 single-station NWP-GHI OLS adaptation 14.24%
  (13.81-14.68, theta_z in degrees; TCDC and 100 km variants not adapted);
  an adapted physical chain 19.05% (18.50-19.58, formula-checked and kept
  unchanged). AnEn and Larson are unified-protocol field-paper adaptations
  with stated deviations. Generic ML/time-series models (XGBoost, RF,
  DLinear, PatchTST, ...) are method controls only. `persist48`, training-day
  gates and similar custom changes are post-hoc exploratory only.
- Business timing: target day `D` uses the WRF run initialized at `D-2`
  12 UTC (`D-2` 20:00 BJT), which arrives around `D-1` 02:00 BJT and is used
  at `D-1` 08:00-09:00 BJT for the whole day `D`. This is day-ahead at the
  business use time; initialization lead is 28-51.75 h (official window
  +28 to +54 h). Feature legality is judged at `D-1` 08:00 BJT:
  `t-24h` power is not yet observed for most daytime targets (withdrawn);
  `t-48h` power is legal but exploratory only.
- Tech stack: Python `>=3.13,<3.14`; `requirements.txt`; never
  install/change packages or environments. Compute updated per user
  instruction on 2026-12-23: full CPU parallelism (`n_jobs=-1`) and GPU
  training (NVIDIA RTX 3070 Ti 8 GB, torch CUDA available) are allowed for
  deep learning; do not shrink epochs/training budget for weak CPU.
  `work/pv_public/vendor/` holds local patched pvlib/pysolar/pytz for the
  author case only (Git-ignored, never redistributed).
- The PVOD 2021 author case is a "toy example"; exact reproduction and the
  audit of its date/tilt/unit/QC issues are in
  `work/pv_public/author_rep/README.md`. It is not a forecasting benchmark.

## 3. Layout

- `docs/pv_forecast_cn.md`: the single main report (design, protocol,
  results, limits).
- `docs/pv_forecasting_reviews_2024_2026_cn.md`: domain literature.
- `work/pv_public/scripts/`: compatibility wrappers and `repo_check.py`.
- `core/`: shared self-written `metrics`, `bootstrap`, `folds`.
- `cases/pv_pvod_day_ahead/`: PVOD day-ahead case scripts and `config.yaml`.
- `work/pv_public/methods/`: method-control and paper-reading tools.
- `work/pv_public/author_rep/`: author-case reproduction and audit.
- `scripts/vendor_wheels.py`: offline wheel download/patch helper for the
  author-case vendor directory (never installs packages into envs).
- `work/pv_public/reports/`: small summary CSV/JSON (tracked); predictions
  and data stay local.
- `refs/`: metadata/notes/figures tracked; PDFs, full text and third-party
  snapshots ignored. Local-only ignored trees: `work/pv_public/vendor/`,
  `refs/PVODataset_repo/`, `work/pv_public/methods/zju_pv_power/`,
  `work/pv_public/methods/ltsf_linear_repo/`,
  `work/pv_public/methods/MATNet_src/`, `data/public_datasets/`.
- `cases/pv_pvod_day_ahead/matnet_baseline.py`: MATNet `fw`-only real-NWP
  adaptation using official MIT `MATNet` class (pure torch loop, no
  `pytorch_lightning`). Smoke/benchmark verified with `branch_equiv_diff=0.0`;
  full 87-fold run not started yet (awaiting user budget confirmation).
- External datasets (profiling only, NO experiments run on them): raw files
  in ignored `data/public_datasets/`; summary tables in
  `work/pv_public/reports/dataset_analysis/` and main report section 9.
- Third-party dataset compliance: DKASC custom export form has reCAPTCHA and
  a 5,000-cell redistribution cap; SOLETE Figshare returned HTTP 403 to
  scripts (user browser download needed). Never bypass captcha/403 or commit
  raw external data/archives/PDFs.

## 4. Commands

```bash
python -X utf8 work/pv_public/scripts/repo_check.py
python -X utf8 cases/pv_pvod_day_ahead/prepare_data.py --zip <zip-path>
python -X utf8 cases/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 cases/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 cases/pv_pvod_day_ahead/pvod_plot.py --report-dir work/pv_public/reports/business_day_ahead --valid-only
python -X utf8 work/pv_public/author_rep/run_cases.py
python -X utf8 work/pv_public/methods/paper_reader.py outline <txt-or-pdf>
```

- Use an activated environment; never hardcode interpreter paths.
- Long runs: progress every 10 folds or 5-10%, small smoke slice first.
- After script/doc edits run `repo_check.py` and `--help` on edited CLIs.
- `pvod_lead.py` and `embargo3_n105083` were rerun on 2026-12-24; only the
  legacy 98,263-row `embargo3` tag is old-frame historical.

## 5. Editing and Git

- Read a file before editing; use the client edit tools, not shell
  redirection. Keep comments/print/exceptions in English. New Python files:
  filename stem <=20 chars, UTF-8 no BOM, 80-col limit, file header
  `# -*- coding: utf-8 -*-`, `# Founded:`, `# Modified:`, `# @author yinlb`.
  Helpers other than `main()` start with `_`; no `sys.path` insertion;
  thresholds/paths live in `cases/pv_pvod_day_ahead/config.yaml` (explicit
  keys, no silent `.get`). Keep float64 metric formulas and seed 20261222
  unless the user agrees to a change affecting metrics by >0.1% relative.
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

Last Updated: 2026-12-24
