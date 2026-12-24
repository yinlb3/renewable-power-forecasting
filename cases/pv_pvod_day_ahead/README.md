# PVOD day-ahead case (`pv_pvod_day_ahead`)

Self-contained code and configuration for the PVOD v5 day-ahead
`business_day_ahead` protocol. Shared self-written evaluation code lives
in `core/` (`metrics`, `bootstrap`, `folds`).

## Layout and data boundary

- `config.yaml`: canonical case configuration (protocol cutoffs, feature
  and baseline parameters). Path values remain relative to the repository
  root and point to `work/pv_public/data`, `work/pv_public/reports` and
  `work/pv_public/logs`.
- Data, predictions and summary reports still live under
  `work/pv_public/` (predictions/data are Git-ignored; small summary
  CSV/JSON files are tracked).
- Compatibility wrappers at `work/pv_public/scripts/<same_name>.py`
  delegate to this directory so existing external loader paths keep
  working.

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

## Author-case vendored dependencies

`work/pv_public/vendor/` is Git-ignored. To build it offline from local
wheels without installing anything into an environment:

```bash
python -X utf8 scripts/vendor_wheels.py patch --wheels-dir work/pv_public/vendor/wheels --out work/pv_public/vendor
```
