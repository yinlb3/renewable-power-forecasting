<h3><a href="README.md">English</a> | <strong>中文</strong></h3>

# 可再生能源功率预测

公开数据、发电侧的新能源功率预测研究。仓库名 `renewable-power-forecasting`；
旧名 `cluster_wind_power` 只是历史沿用。

## 定位与当前范围

- 当前主线是**短期/日前预测**；未来超短期作为独立案例、独立协议加入。
  风光共用一个仓库，但各案例的协议与对比表不混用。
- 当前采用 **PVOD v5** 公开光伏数据。**PVOD 只是现阶段的研究数据，
  不是仓库的永久数据范围**；后续可扩展到其他公开数据集（PVDAQ、SOLETE、
  DKASC 等，需另配当年实际起报的 NWP），并增加风电或超短期案例。
- 代码布局已迁移（2026-12-24）：`core/` 放自写公共评估函数（`metrics`、
  `bootstrap`、`folds`），`cases/pv_pvod_day_ahead/` 放 PVOD 日前案例脚本
  与 `config.yaml`；旧 `work/pv_public/scripts/` 保留兼容包装层，数据、
  汇总报告和日志仍放在 `work/pv_public/`。后续新案例再建独立 `cases/`。
- 只使用公开数据；本地私有数据及其派生表绝不提交或上传。
- 代码 MIT；PVOD 数据 CC BY 4.0（Yao et al., *Solar Energy* 230 (2021)
  122–130）。第三方源码快照、McClear 输入、论文 PDF/全文与数据文件不入 Git。

## 当前结果

主协议 `business_day_ahead`（训练截止月首 −16 h，87 折、105,083 条白天
样本、317 个目标日，7 个合法模型，不用任何 `persist` 特征）：

| 模型 | nRMSE_cap% (95% CI) |
|---|---:|
| lgbm_full | 12.93 (12.45–13.41) |
| lgbm_phys | 13.49 (13.08–13.90) |
| linear_sw_cosz | 14.15 (13.72–14.59) |
| lgbm_swdown | 14.59 (14.16–15.04) |
| linear_swdown | 14.76 (14.30–15.22) |
| climatology | 18.92 (18.39–19.43) |
| nwp_direct | 19.27 (18.77–19.74) |

结果源：`work/pv_public/reports/business_day_ahead/summary.json`。旧 104,500
条样本框上的 `embargo3` 敏感性与 DLinear、`p48` 等探索数字未在新框重跑，
只作历史对照；XGB、RF（3 seeds）与 OLS14 已在 105,083 新框作为方法对照重跑
（见 `reports/method_controls_105083/`），详见
[docs/pv_forecast_cn.md](docs/pv_forecast_cn.md)。
统一协议领域基线状态（2026-12-23）：AnEn 14.34%（95% CI
13.88–14.83）；Larson 2016 单站 NWP-GHI 最小二乘适配 14.24%
（13.81–14.68）；适配版物理链 19.05%（18.50–19.58）。详见
[docs/pv_forecast_cn.md](docs/pv_forecast_cn.md) 第 3 节。

## 环境与运行

- Python `>=3.13,<3.14`；依赖与版本下限见 [requirements.txt](requirements.txt)。
  允许 CPU 全并行与深度学习 GPU 训练；安装包由用户自行在选定环境完成。
- 数据：从 ScienceDB（DOI `10.11922/sciencedb.01094`）网页下载 V5 的
  `PVODdatasets_v1.0.zip`（7,983,824 bytes，sha256
  `0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e`）。
  原始/处理数据与预测 parquet 只留本地。

```bash
python -X utf8 cases/pv_pvod_day_ahead/prepare_data.py --zip <zip路径>
python -X utf8 cases/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 cases/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 cases/pv_pvod_day_ahead/pvod_plot.py --report-dir work/pv_public/reports/business_day_ahead --valid-only
python -X utf8 work/pv_public/scripts/repo_check.py
```

- `pvod_lead.py` 与新 72 h 敏感性 `embargo3_n105083`（83 折、98,846 行）
  已于 2026-12-24 在新样本框完成；仅旧 98,263 行 `embargo3` 留作历史对照。
- 作者案例复现与审计：见 [work/pv_public/author_rep/README.md](work/pv_public/author_rep/README.md)；
  其旧版 `pvlib`/pysolar 本地源码在 `work/pv_public/vendor/`，不入 Git。
- 文献阅读工具与候选筛选：见 [work/pv_public/README.md](work/pv_public/README.md)。
- 文献综述：[docs/pv_forecasting_reviews_2024_2026_cn.md](docs/pv_forecasting_reviews_2024_2026_cn.md)；
  文献索引与本地 PDF 边界：[refs/README.md](refs/README.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `docs/pv_forecast_cn.md` | 唯一主报告：设计、协议、结果、限制 |
| `docs/pv_forecasting_reviews_2024_2026_cn.md` | 领域文献与候选基线 |
| `core/` | 自写公共指标、bootstrap 与切折函数 |
| `cases/pv_pvod_day_ahead/` | PVOD 日前案例脚本与 `config.yaml` |
| `work/pv_public/scripts/` | 兼容包装层与 `repo_check.py` |
| `work/pv_public/methods/` | 通用方法对照与文献阅读工具（结果多为旧框历史） |
| `work/pv_public/author_rep/` | PVOD 2021 作者案例复现与审计 |
| `work/pv_public/reports/` | 汇总指标（小型 CSV/JSON 可入库；预测 parquet 只留本地） |
| `refs/` | 文献元数据、阅读摘抄、作者参考图；PDF 与本地源码快照不入 Git |

本地保留且被 `.gitignore` 忽略的目录：`work/pv_public/data/`、
`refs/papers/`、`refs/text/`、`refs/supplementary/`、
`refs/PVODataset_repo/`、`work/pv_public/vendor/`、
`work/pv_public/methods/zju_pv_power/`、`work/pv_public/methods/ltsf_linear_repo/`。

## 作者与更新

- Author: yinlb (yinlb3@foxmail.com)
- 更新：2026-12-24

<h3><a href="README.md">English</a> | <strong>中文</strong></h3>
