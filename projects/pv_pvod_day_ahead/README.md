# PVOD Day-Ahead Subproject (`pv_pvod_day_ahead`)

Self-contained subproject for the PVOD v5 day-ahead `business_day_ahead`
protocol inside the `renewable-power-forecasting` monorepo.

- Main report (design, protocol, results, limits):
  [report_cn.md](report_cn.md) (Chinese).
- Cross-project shared evaluation code lives in `../../core/` (`metrics`,
  `bootstrap`, `folds`); repository-level tools live in `../../scripts/`.

## Layout and data boundary

- `config.yaml`: canonical subproject configuration (business cutoffs, sample
  rule, baseline and ablation parameters). Path values are relative to the
  repository root and point to `data/`, `reports/` and `logs/` under this
  subproject. Sections `anen`, `physical_chain`, `matnet`, `improve`,
  `improve_feat`, `matnet_dayloss` and `stage_diag` hold fixed parameters.
- Scripts at the root of this folder: data preparation (`prepare_data.py`,
  `audit_pvod.py`), primary forecast, lead and plot scripts (`pvod_forecast.py`,
  `pvod_lead.py`, `pvod_plot.py`), MATNet scripts (`matnet_baseline.py`, `mat_dayloss.py`,
  `mat_minmax.py`) and stage synthesis/improvement scripts (`bl_diag.py`,
  `sota_eval.py`, `sota_sub.py`, `dayloss_eval.py`, `imp_run.py`, `imp_deep.py`,
  `imp_feat.py`, `feat_deep.py`).
- Subfolders inside this subproject:
  - `baselines/`: unified-protocol non-deep domain baselines (AnEn, Larson OLS,
    simplified physical chain).
  - `method_controls/`: generic method controls and historical-frame checks,
    `method_register.csv` and companion screening notes.
  - `cross_unet/`: Cross-Unet official reproduction and business-window
    adaptation scripts (contains history inputs; reported separately).
  - `author_case/`: PVOD 2021 author "toy example" reproduction and audit, plus
    `vendor_wheels.py` (offline vendor builder, never installs into envs).
  - `dataset_tools/`: candidate external-dataset download/profiling tools
    (current stage: data preparation and review only, no model experiments).
  - `literature/`: reading notes (`reading_notes/`), catalog, literature review
    and `index.json`; PDFs, extracted texts and supplementary files are local-only.
  - `reports/`: summary CSV/JSON tables. Current primary summaries remain
    tracked in Git; **all new files under `reports/` are Git-ignored** and stay
    local. Prediction parquets are local and Git-ignored.

Local-only Git-ignored folders inside this subproject: `data/` (including
`data/public_datasets/` external dataset archive), `logs/`, `local_src/`
(`vendor/`, `PVODataset_repo/`, `MATNet_src/`, `zju_pv_power/`,
`ltsf_linear_repo/`), and `cross_unet_review_pack/` (local Cross-Unet publisher
review dossier and local helper scripts, never committed).

- MATNet local prerequisite: `matnet_baseline.py`, `mat_dayloss.py` and
  `mat_minmax.py` use `local_src/MATNet_src/model_core.py` (Git-ignored local
  extraction of the official MIT `MATNet` `nn.Module` and layer classes from
  `arco-group/MATNet` commit `4e897186045fefbee687fb459692da985dec3918`) plus
  the local primary prediction parquet produced by `pvod_forecast.py --tag
  business_day_ahead`.

## Commands (run from repository root)

```bash
python -X utf8 projects/pv_pvod_day_ahead/prepare_data.py --zip <zip-path>
python -X utf8 projects/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 projects/pv_pvod_day_ahead/pvod_forecast.py --tag embargo3_n105083 --embargo-hours 72
python -X utf8 projects/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 projects/pv_pvod_day_ahead/pvod_plot.py --report-dir projects/pv_pvod_day_ahead/reports/business_day_ahead --valid-only
python -X utf8 scripts/repo_check.py
```

Withdrawn 0 h leakage diagnostics (`main`, `sensitivity`), pilot and legacy
`embargo3` outputs have been removed from Git tracking; their archival notes
live in [../../ARCHIVE_cn.md](../../ARCHIVE_cn.md). Never cite them.

## SOTA and improvement scripts (write to a NEW `--out-dir` only)

Stage and ablation scripts in this folder refuse to overwrite an existing
`--out-dir`. Representative commands:

```bash
python -X utf8 projects/pv_pvod_day_ahead/matnet_baseline.py --out-dir projects/pv_pvod_day_ahead/reports/<new_matnet_dir>
python -X utf8 projects/pv_pvod_day_ahead/mat_dayloss.py --mask-mode train_and_val --out-dir projects/pv_pvod_day_ahead/reports/<new_dayval_dir>
python -X utf8 projects/pv_pvod_day_ahead/mat_minmax.py --out-dir projects/pv_pvod_day_ahead/reports/<new_minmax_dir>
python -X utf8 projects/pv_pvod_day_ahead/imp_run.py --out-dir projects/pv_pvod_day_ahead/reports/<new_imp_dir>
python -X utf8 projects/pv_pvod_day_ahead/imp_feat.py --out-dir projects/pv_pvod_day_ahead/reports/<new_feat_dir>
python -X utf8 projects/pv_pvod_day_ahead/feat_deep.py --input-dir <imp_feat_dir> --out-dir projects/pv_pvod_day_ahead/reports/<new_feat_summary_dir>
```

Full command list is in [report_cn.md](report_cn.md) section 8.

## Author-case vendored dependencies

`local_src/vendor/` is Git-ignored. To build it offline from local wheels
without installing anything into an environment:

```bash
python -X utf8 projects/pv_pvod_day_ahead/author_case/vendor_wheels.py patch --wheels-dir projects/pv_pvod_day_ahead/local_src/vendor/wheels --out projects/pv_pvod_day_ahead/local_src/vendor
```

## Author

- **Author**: yinlb (yinlb3@foxmail.com)
- Last Updated: 2026-12-31
