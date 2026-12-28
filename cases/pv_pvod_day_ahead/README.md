# PVOD day-ahead case (`pv_pvod_day_ahead`)

Self-contained code and configuration for the PVOD v5 day-ahead
`business_day_ahead` protocol. Shared self-written evaluation code lives
in `core/` (`metrics`, `bootstrap`, `folds`).

## Layout and data boundary

- `config.yaml`: canonical case configuration (protocol cutoffs, feature
  and baseline parameters). Path values remain relative to the repository
  root and point to `work/pv_public/data`, `work/pv_public/reports` and
  `work/pv_public/logs`. Sections `anen`, `physical_chain` and `matnet`
  cover the domain baselines and MATNet `fw`-only SOTA adaptation; sections
  `improve`, `improve_feat` and `matnet_dayloss` hold the fixed parameters
  of the improvement ablations and loss-mask intervention.
- Data, predictions and summary reports still live under
  `work/pv_public/` (predictions/data are Git-ignored; small summary
  CSV/JSON files are tracked).
- Compatibility wrappers at `work/pv_public/scripts/<same_name>.py`
  delegate to this directory so existing external loader paths keep
  working.
- MATNet local prerequisite: `matnet_baseline.py` and `mat_dayloss.py` load
  `work/pv_public/methods/MATNet_src/model_core.py` (Git-ignored local
  extraction of the official MIT `MATNet` `nn.Module` class and its layer
  classes from `arco-group/MATNet` commit
  `4e897186045fefbee687fb459692da985dec3918`, `src/model.py` + `src/layers.py`,
  without `pytorch_lightning`) plus the local primary prediction parquet
  produced by `pvod_forecast.py --tag business_day_ahead`.

## Commands (run from repository root)

```bash
python -X utf8 cases/pv_pvod_day_ahead/prepare_data.py --zip <zip-path>
python -X utf8 cases/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 cases/pv_pvod_day_ahead/pvod_forecast.py --tag embargo3_n105083 --embargo-hours 72
python -X utf8 cases/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 cases/pv_pvod_day_ahead/pvod_plot.py --report-dir work/pv_public/reports/business_day_ahead --valid-only
python -X utf8 work/pv_public/scripts/repo_check.py
```

Never overwrite `main` or `sensitivity` (withdrawn 0 h leakage
diagnostics). Re-running `pvod_forecast.py` or `pvod_lead.py` with default
tags overwrites existing local reports; pass a new `--tag` or
`--report-dir`/`--out-dir` where applicable when exploring.

## SOTA and improvement scripts (write to a NEW `--out-dir` only)

`matnet_baseline.py`, `mat_dayloss.py` and the analysis/ablation scripts in
`work/pv_public/methods/` refuse to overwrite an existing `--out-dir`:

```bash
python -X utf8 cases/pv_pvod_day_ahead/matnet_baseline.py --out-dir work/pv_public/reports/<new_matnet_dir>
python -X utf8 cases/pv_pvod_day_ahead/mat_dayloss.py --mask-mode train_and_val --out-dir work/pv_public/reports/<new_dayval_dir>
python -X utf8 work/pv_public/methods/imp_run.py --out-dir work/pv_public/reports/<new_imp_dir>
python -X utf8 work/pv_public/methods/imp_feat.py --out-dir work/pv_public/reports/<new_feat_dir>
python -X utf8 work/pv_public/methods/feat_deep.py --input-dir <imp_feat_dir> --out-dir work/pv_public/reports/<new_feat_summary_dir>
```

Full command list and result summaries are in
`docs/pv_forecast_cn.md` sections 4.2–4.6 and section 8 (Chinese).

## Author-case vendored dependencies

`work/pv_public/vendor/` is Git-ignored. To build it offline from local
wheels without installing anything into an environment:

```bash
python -X utf8 scripts/vendor_wheels.py patch --wheels-dir work/pv_public/vendor/wheels --out work/pv_public/vendor
```
