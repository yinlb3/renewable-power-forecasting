<h3><a href="README_cn.md">中文</a> | <strong>English</strong></h3>

# Renewable Power Forecasting

Public-data, generation-side renewable power forecasting across self-contained subprojects.

The repository name is `renewable-power-forecasting`; `cluster_wind_power` is
only a historical name. Subprojects live side by side under `projects/`, each
self-contained with its own literature/materials, report, configuration,
scripts, baselines and summary result tables. Shared cross-project code lives
only in `core/`, and repository-level tools live only in `scripts/`.

## Scope and subprojects

- Wind and PV can share this repository, but never share protocols or result
  tables. Subprojects differ in data, time scale or method family and each keeps
  its own business-time feature legality rules and protocols.
- Current stage experiments run **only on PVOD v5** under the short-term /
  day-ahead protocol. PVOD v5 is the dataset of the current subproject, not a
  permanent boundary of the repository.
- Future subprojects (ultra-short-term, wind, long-term, new public datasets)
  go in a new `projects/<subproject>/` folder with their own protocol and
  contemporaneous archived NWP where needed, **only on user request**. No model
  experiments are run on external candidate datasets in the current stage.

| Subproject path | Topic and current status |
|---|---|
| `projects/pv_pvod_day_ahead/` | PVOD v5 day-ahead PV power forecasting; primary protocol `business_day_ahead` (main report `report_cn.md`) |
| `projects/llm_short_term_pv/` | LLM-based PV output forecasting (Qwen3.5-2B). The 7-day v2 line was withdrawn on 2026-12-31; the subproject is being revised to day-ahead (1-day) horizon with 10-station shared modeling (historical plan `research_plan_cn.md`; withdrawal notes in `ARCHIVE_cn.md`) |

## Current primary results

### PVOD day-ahead (`projects/pv_pvod_day_ahead`)

Primary protocol `business_day_ahead` (training cutoff at month start minus
16 h; 87 folds, 105,083 daytime samples, 317 target days; seven valid models,
no `persist` feature):

| Model | nRMSE_cap% (95% CI) |
|---|---:|
| lgbm_full | 12.93 (12.45–13.41) |
| lgbm_phys | 13.49 (13.08–13.90) |
| linear_sw_cosz | 14.15 (13.72–14.59) |
| lgbm_swdown | 14.59 (14.16–15.04) |
| linear_swdown | 14.76 (14.30–15.22) |
| climatology | 18.92 (18.39–19.43) |
| nwp_direct | 19.27 (18.77–19.74) |

Source: `projects/pv_pvod_day_ahead/reports/business_day_ahead/summary.json`.
Full layered comparisons (domain baselines, method controls, Cross-Unet with
history, SOTA and improvement ablations) are in
[projects/pv_pvod_day_ahead/report_cn.md](projects/pv_pvod_day_ahead/report_cn.md)
(Chinese): domain baselines AnEn 14.34%, Larson adaptation 14.24%, physical
chain 19.05%; MATNet `fw` adaptation 14.98%; non-primary improvement candidate
`f_phys_ctx` 12.75% (promotion requires explicit user approval). Persson GBRT
is excluded from day-ahead baselines (1–6 h task).

### LLM PV output subproject (`projects/llm_short_term_pv`)

**Withdrawn 7-day v2 line (2026-12-31).** Its 7-day NWP windows concatenated
seven different daily-ahead runs rather than a single operational run and its
reported metrics (including 12.098% nRMSE) are withdrawn. `results_cn.md` and
the v2 summary CSV/JSON files were removed from Git tracking and archived
locally outside the repository. The current revision uses a 1-day horizon
following published PVOD window rules on all 10 stations; its manuscript and
tables are local working files (`paper/manuscript/论文_v4.md`, untracked) and
no Git-tracked summary is published yet. All withdrawn protocols are
documented in [ARCHIVE_cn.md](ARCHIVE_cn.md) and must never be cited as
current results.

## Environment and usage

- Python `>=3.13,<3.14`; packages and version floors are in
  [requirements.txt](requirements.txt). Full CPU parallelism and GPU training
  are allowed; package installation is left to the user in the chosen environment.
- PVOD v5 data: download `PVODdatasets_v1.0.zip` (7,983,824 bytes, SHA-256
  `0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e`) from
  ScienceDB (DOI `10.11922/sciencedb.01094`) in a browser. Raw/processed data,
  prediction parquets, logs and PDFs stay local and Git-ignored.

```bash
python -X utf8 projects/pv_pvod_day_ahead/prepare_data.py --zip <path-to-zip>
python -X utf8 projects/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 projects/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 projects/pv_pvod_day_ahead/pvod_plot.py --report-dir projects/pv_pvod_day_ahead/reports/business_day_ahead --valid-only
python -X utf8 scripts/repo_check.py
```

- Stage scripts in `projects/pv_pvod_day_ahead/` write only to a **new**
  `--out-dir` and refuse to overwrite existing directories. MATNet runs also
  need local `projects/pv_pvod_day_ahead/local_src/MATNet_src/model_core.py`.
- Author-case reproduction and audit:
  [author_case/README.md](projects/pv_pvod_day_ahead/author_case/README.md).
- Literature notes, review and PDF boundary:
  [literature/README.md](projects/pv_pvod_day_ahead/literature/README.md) and
  [PV literature review](projects/pv_pvod_day_ahead/literature/pv_forecasting_reviews_2024_2026_cn.md).

## Layout and Git tracking policy

| Path | Contents |
|---|---|
| `ARCHIVE_cn.md` | Single consolidated archive of abandoned, withdrawn and historical protocols/results (reference only, never cite as current results) |
| `AGENTS.md` | Project-specific agent guide and invariants |
| `projects/` | Container holding only self-contained subprojects (each has its own README/report, config, scripts and literature) |
| `core/` | Cross-project shared self-written `metrics`, `bootstrap`, `folds` and `progress_bar` |
| `scripts/` | Repository-level checks and general paper-reading tools (`repo_check.py`, `paper_reader.py`, `paper_digest.py` and `digest_*` modules) |

Git tracking policy for `reports/`: current primary summaries remain tracked
for reproducibility, while `.gitignore` rule `**/reports/` ensures **new files
under any `reports/` directory stay local and untracked**. Withdrawn diagnostic
outputs and obsolete first-round LLM summary tables have been removed from Git
tracking (local copies remain on disk in existing checkouts).

Local-only, `.gitignore`d content inside `projects/pv_pvod_day_ahead/`:
`data/` (prepared PVOD data and `public_datasets/` downloads), `logs/`,
`local_src/` (`vendor/`, `PVODataset_repo/`, `MATNet_src/`, `zju_pv_power/`,
`ltsf_linear_repo/`), `literature/papers/`, `literature/text/`,
`literature/supplementary/`, and `cross_unet_review_pack/`.

## Author

- **Author**: yinlb (yinlb3@foxmail.com)
- Last Updated: 2026-12-31

<h3><a href="README_cn.md">中文</a> | <strong>English</strong></h3>
