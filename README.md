<h3><a href="README_cn.md">中文</a> | <strong>English</strong></h3>

# Renewable Power Forecasting

Public-data research on renewable power forecasting for the generation side.
The repository name is `renewable-power-forecasting`; `cluster_wind_power`
is only a historical name.

## Scope

- The current mainline is **short-term / day-ahead forecasting**. Ultra-short-
  term forecasting will be added later as an independent case and protocol.
  Wind and PV share the repository, but their protocols and result tables are
  never mixed.
- The current study uses the public **PVOD v5** PV dataset. **PVOD is only
  the research dataset for the present stage, not the permanent scope of the
  repository.** Later cases may use other public datasets (PVDAQ, SOLETE,
  DKASC, etc.; observational-only datasets need contemporaneous NWP
  forecasts) and may cover wind or ultra-short-term forecasting.
- Agreed architecture, not yet migrated: `core/` for shared self-written
  evaluation code (`metrics`, `bootstrap`, `folds`) and
  `cases/<case_name>/` for self-contained cases. The first-commit minimal
  preparation keeps the current `work/pv_public/` layout; no migration or
  `core/` implementation yet.
- Public data only; private local datasets and their derivatives must never
  be committed or uploaded.
- Code is MIT-licensed; PVOD data remain CC BY 4.0 (Yao et al., *Solar
  Energy* 230 (2021) 122–130). Third-party source snapshots, McClear inputs,
  publisher PDFs/full text and data/prediction files are not in Git.

## Current result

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

Source: `work/pv_public/reports/business_day_ahead/summary.json`. The
`embargo3` sensitivity and the generic method controls/exploratory results
were computed on the previous 104,500-row frame and have not been rerun on
the current frame; they are historical references only. See
[docs/pv_forecast_cn.md](docs/pv_forecast_cn.md) (Chinese) for details.
No field-paper baseline has been reproduced yet; selecting and reproducing
one is the first priority.

## Environment and usage

- Python `>=3.13,<3.14`; declared packages and version floors are in
  [requirements.txt](requirements.txt). CPU only, at most 8 threads; package
  installation is left to the user in the chosen environment.
- Data: download `PVODdatasets_v1.0.zip` (V5, 7,983,824 bytes, SHA-256
  `0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e`) from
  ScienceDB (DOI `10.11922/sciencedb.01094`) in a browser. Raw/processed
  data and prediction parquet stay local.

```bash
python -X utf8 work/pv_public/scripts/prepare_data.py --zip <path-to-zip>
python -X utf8 work/pv_public/scripts/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 work/pv_public/scripts/pvod_lead.py
python -X utf8 work/pv_public/scripts/pvod_plot.py --report-dir work/pv_public/reports/business_day_ahead --valid-only
python -X utf8 work/pv_public/scripts/repo_check.py
```

- `pvod_lead.py` was not rerun in this pass; the `embargo3` sensitivity was
  not rerun on the current sample frame.
- Author-case reproduction and audit:
  [work/pv_public/author_rep/README.md](work/pv_public/author_rep/README.md).
  Its legacy `pvlib`/pysolar sources under `work/pv_public/vendor/` stay
  local and are not in Git.
- Method-control scripts and paper-reading tools:
  [work/pv_public/README.md](work/pv_public/README.md).
- Literature review:
  [docs/pv_forecasting_reviews_2024_2026_cn.md](docs/pv_forecasting_reviews_2024_2026_cn.md)
  (Chinese); reference index and local PDF boundary:
  [refs/README.md](refs/README.md).

## Layout

| Path | Contents |
|---|---|
| `docs/pv_forecast_cn.md` | The single main report: design, protocol, results, limits |
| `docs/pv_forecasting_reviews_2024_2026_cn.md` | Domain literature and baseline candidates |
| `work/pv_public/scripts/` | Data preparation, forecast, lead, plot, self-check |
| `work/pv_public/methods/` | Generic method controls and paper-reading tools (mostly old-frame results) |
| `work/pv_public/author_rep/` | PVOD 2021 author-case reproduction and audit |
| `work/pv_public/reports/` | Summary metrics (small CSV/JSON can be tracked; prediction parquet stays local) |
| `refs/` | Literature metadata, reading notes, author figures; PDFs/source snapshots are local only |

Local-only, `.gitignore`d directories: `work/pv_public/data/`,
`refs/papers/`, `refs/text/`, `refs/supplementary/`,
`refs/PVODataset_repo/`, `work/pv_public/vendor/`,
`work/pv_public/methods/zju_pv_power/`, and
`work/pv_public/methods/ltsf_linear_repo/`.

## Author

- **Author**: yinlb (yinlb3@foxmail.com)
- Updated: 2026-12-23

<h3><a href="README_cn.md">中文</a> | <strong>English</strong></h3>
