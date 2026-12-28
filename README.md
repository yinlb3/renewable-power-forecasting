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
  forecasts) and may cover wind or ultra-short-term forecasting. In the
  current stage, experiments are run **only on PVOD v5**; candidate external
  datasets have only been profiled/prepared and are not benchmarked here.
- Code layout: `core/` for shared self-written evaluation code
  (`metrics`, `bootstrap`, `folds`) and `cases/pv_pvod_day_ahead/` for the
  PVOD day-ahead case scripts and `config.yaml`. Legacy
  `work/pv_public/scripts/` wrappers remain for compatibility; data,
  reports and logs stay under `work/pv_public/`.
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

Source: `work/pv_public/reports/business_day_ahead/summary.json`. The old
104,500-row `embargo3` (98,263 rows) and DLinear/`p48` explorations remain
historical; XGBoost, RF (3 seeds) and OLS14 were rerun as method controls in
`reports/method_controls_105083/`, and the new 72 h sensitivity
`embargo3_n105083` (83 folds, 98,846 rows) plus lead analysis were completed
on 2026-12-24. See [docs/pv_forecast_cn.md](docs/pv_forecast_cn.md)
(Chinese) for details.
Unified-protocol domain baselines (2026-12-23): AnEn 14.34%
(95% CI 13.88-14.83); Larson 2016 single-station NWP-GHI OLS adaptation
14.24% (13.81-14.68); an adapted physical chain 19.05% (18.50-19.58).
See [docs/pv_forecast_cn.md](docs/pv_forecast_cn.md) sections 3 and 4.1.

### Baseline - SOTA - improvement status (2026-12-26)

The staged pipeline (`baseline -> SOTA -> improvement`) was completed on
PVOD v5 under the unchanged `business_day_ahead` protocol (87 folds,
105,083 daytime rows). **The primary 7-model table above is unchanged.**

- **Baseline**: `lgbm_full` (12.93%) leads domain adaptations and linear
  anchors; its gain over `linear_sw_cosz` is concentrated in transitional
  cloud regimes (`cs_index` 0.4-0.75), while overcast-like NWP
  (`cs_index < 0.4`) shows no significant gain over linear. Persson GBRT was
  excluded from day-ahead candidates after full-text verification (it is a
  1-6 h short-term model).
- **SOTA (NWP-only adaptation)**: MATNet `fw`-only on real WRF NWP reaches
  **14.98% (95% CI 14.53-15.42)** under fixed 200 epochs (`reports/matnet_nwp_business_day_ahead/`).
  Six folds (all in `station09`) collapse to near-zero predictions; on the
  same non-collapsed subset (98,178 rows) MATNet (14.43%) ties
  `linear_sw_cosz` (14.53%) and still trails `lgbm_full` (13.25%). Cross-Unet
  (14.13%) uses historical LMD/power and stays in a separate table.
- **Improvement candidate (not yet promoted to the primary table)**:
  Augmenting the 14 base features with 6 physical decomposition/transposition
  features and 5 business-legal NWP intra-day context features (same LGBM
  hyperparameters) gives **`f_phys_ctx` at 12.75% (95% CI 12.29-13.20)** for
  the primary seed (paired difference vs `lgbm_full` -0.185 pp, 95% CI
  -0.264 to -0.106). Across three seeds (paired against same-seed retrained
  baselines) improvements are -0.185 / -0.304 / -0.224 pp (all 95% CIs < 0);
  the 3-seed mean prediction reaches **12.67%**. Promotion to the primary
  model requires explicit user approval. Details: `docs/pv_forecast_cn.md`
  sections 4.2-4.6 (Chinese).

## Environment and usage

- Python `>=3.13,<3.14`; declared packages and version floors are in
  [requirements.txt](requirements.txt). Full CPU parallelism and GPU
  training (for deep learning) are allowed; package installation is left
  to the user in the chosen environment.
- Data: download `PVODdatasets_v1.0.zip` (V5, 7,983,824 bytes, SHA-256
  `0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e`) from
  ScienceDB (DOI `10.11922/sciencedb.01094`) in a browser. Raw/processed
  data and prediction parquet stay local.

```bash
python -X utf8 cases/pv_pvod_day_ahead/prepare_data.py --zip <path-to-zip>
python -X utf8 cases/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 cases/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 cases/pv_pvod_day_ahead/pvod_plot.py --report-dir work/pv_public/reports/business_day_ahead --valid-only
python -X utf8 work/pv_public/scripts/repo_check.py
```

- Stage scripts (`matnet_baseline.py`, `mat_dayloss.py`, and the
  baseline/SOTA/improvement scripts under `work/pv_public/methods/`) write
  only to a **new** `--out-dir` and refuse to overwrite existing
  directories; they require the local primary prediction parquet from
  `pvod_forecast.py --tag business_day_ahead` (and local `MATNet_src/` for
  MATNet runs). Full commands: [docs/pv_forecast_cn.md](docs/pv_forecast_cn.md)
  section 8 and [cases/pv_pvod_day_ahead/README.md](cases/pv_pvod_day_ahead/README.md).
- `pvod_lead.py` and the 72 h sensitivity `embargo3_n105083` were rerun on
  the current sample frame; only the legacy 98,263-row `embargo3` tag is
  old-frame historical.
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
| `core/` | Shared self-written metrics, bootstrap and fold builders |
| `cases/pv_pvod_day_ahead/` | PVOD day-ahead case scripts and `config.yaml` |
| `work/pv_public/scripts/` | Compatibility wrappers and `repo_check.py` |
| `work/pv_public/methods/` | Method controls, field baselines, SOTA/improvement ablations and paper tools |
| `work/pv_public/author_rep/` | PVOD 2021 author-case reproduction and audit |
| `work/pv_public/reports/` | Summary metrics (small CSV/JSON can be tracked; prediction parquet stays local) |
| `refs/` | Literature metadata, reading notes, author figures; PDFs/source snapshots are local only |

Local-only, `.gitignore`d directories: `work/pv_public/data/`,
`refs/papers/`, `refs/text/`, `refs/supplementary/`,
`refs/PVODataset_repo/`, `work/pv_public/vendor/`,
`work/pv_public/methods/zju_pv_power/`, and
`work/pv_public/methods/ltsf_linear_repo/`, and
`work/pv_public/methods/MATNet_src/`.

## Author

- **Author**: yinlb (yinlb3@foxmail.com)
- Updated: 2026-12-28

<h3><a href="README_cn.md">中文</a> | <strong>English</strong></h3>
