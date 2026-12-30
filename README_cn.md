<h3><a href="README.md">English</a> | <strong>中文</strong></h3>

# 可再生能源功率预测

公开数据、发电侧的新能源功率预测研究，由多个自包含子项目并列组成。
仓库名 `renewable-power-forecasting`；`cluster_wind_power` 只是历史旧名。

所有子项目统一放在 `projects/` 下，彼此平级、各自自包含（文献与资料、报告、
配置、实验脚本、基线、汇总结果表都在各自子项目文件夹内）。跨子项目共享的
自写代码只放 `core/`，仓库级检查与通用文献工具只放 `scripts/`。不再按文件
类型把同一个子项目的代码、基线、文献和报告拆散到不同顶层目录。

## 定位与子项目清单

- 风光可共用一个仓库，但绝不共用协议、不混对比表。各子项目在数据、时间尺度
  或方法体系上不同，各自固定自己的业务时点合法性与实验协议。
- 现阶段预测实验**只在 PVOD v5** 上按短期/日前主协议开展；PVOD v5 是当前子
  项目的数据，不是整个仓库的永久范围。
- 未来新子项目（超短期、风电、长期、新公开数据集独立基准）在 `projects/` 下
  新建 `projects/<子项目名>/` 并制定独立协议（观测数据须配同期实际起报 NWP），
  **只有用户明确要求才启动**。现阶段不对外部候选数据集做对比实验。

| 子项目路径 | 课题与当前状态 |
|---|---|
| `projects/pv_pvod_day_ahead/` | PVOD v5 日前光伏功率预测；主协议 `business_day_ahead` 已完成（主报告 `report_cn.md`） |
| `projects/llm_short_term_pv/` | 基于大语言模型的短期光伏功率预测（Qwen3.5-0.8B）；PC3070 上正式单 seed（20261222）实验已完成，计划 `research_plan_cn.md`、结果 `results_cn.md` |

## 当前主结果（`projects/pv_pvod_day_ahead`）

主协议 `business_day_ahead`（训练截止月首 −16 h，87 折、105,083 条白天样本、
317 个目标日，7 个合法模型，不用任何 `persist` 特征）：

| 模型 | nRMSE_cap% (95% CI) |
|---|---:|
| lgbm_full | 12.93 (12.45–13.41) |
| lgbm_phys | 13.49 (13.08–13.90) |
| linear_sw_cosz | 14.15 (13.72–14.59) |
| lgbm_swdown | 14.59 (14.16–15.04) |
| linear_swdown | 14.76 (14.30–15.22) |
| climatology | 18.92 (18.39–19.43) |
| nwp_direct | 19.27 (18.77–19.74) |

结果源：`projects/pv_pvod_day_ahead/reports/business_day_ahead/summary.json`。
完整分层对照与消融见主报告
[projects/pv_pvod_day_ahead/report_cn.md](projects/pv_pvod_day_ahead/report_cn.md)。
几个关键非主表结论：

- 统一协议领域基线：AnEn 14.34%（95% CI 13.88–14.83）、Larson 2016 NWP-GHI OLS
  适配 14.24%（13.81–14.68）、适配版物理链 19.05%（18.50–19.58）。Persson GBRT
  经全文核实属 1–6 h 短临任务，已移出日前基线候选。
- MATNet `fw`-only 纯 NWP 适配 **14.98%（95% CI 14.53–15.42）**（`station09`
  6 折塌缩；非塌缩同子集 14.43% 与线性 14.53% 无显著差异）；目标 min-max 缩放补充
  消融变体（`mat_minmax.py`）为 **14.27%（13.78–14.77）**、0 塌缩，不冒充主结果。
- 已验证改进候选（**尚未晋升主表**）：`f_phys_ctx`（25 特征、LGBM 超参不变）
  主种子 **12.75%**（相对 `lgbm_full` 配对改善 −0.185 pp，95% CI −0.264 ~
  −0.106），3 seeds 均值预测 12.67%；是否晋升须用户明确批准。

## 环境与运行

- Python `>=3.13,<3.14`；依赖与版本下限见 [requirements.txt](requirements.txt)。
  允许 CPU 全并行与 GPU 训练；安装包由用户在选定环境自行完成。
- PVOD v5 数据：浏览器从 ScienceDB（DOI `10.11922/sciencedb.01094`）下载
  `PVODdatasets_v1.0.zip`（7,983,824 bytes，SHA-256 `0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e`）。
  原始/处理数据、预测 parquet、日志与 PDF 只留本地并被 Git 忽略。

```bash
python -X utf8 projects/pv_pvod_day_ahead/prepare_data.py --zip <zip路径>
python -X utf8 projects/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 projects/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 projects/pv_pvod_day_ahead/pvod_plot.py --report-dir projects/pv_pvod_day_ahead/reports/business_day_ahead --valid-only
python -X utf8 scripts/repo_check.py
```

- 子项目内的阶段脚本只写入新的 `--out-dir` 并拒绝覆盖已有目录；MATNet 运行
  还需本地忽略的 `projects/pv_pvod_day_ahead/local_src/MATNet_src/model_core.py`。
- 作者案例复现与审计：见
  [author_case/README.md](projects/pv_pvod_day_ahead/author_case/README.md)。
- 文献笔记、综述与本地 PDF 边界：见
  [literature/README.md](projects/pv_pvod_day_ahead/literature/README.md) 与
  [光伏文献综述](projects/pv_pvod_day_ahead/literature/pv_forecasting_reviews_2024_2026_cn.md)。

## 目录结构

| 路径 | 内容 |
|---|---|
| `projects/` | 子项目总容器，只放平级的自包含子项目文件夹（含各自的 README/报告、配置、脚本、文献与汇总结果） |
| `core/` | 跨子项目共享的自写 `metrics`、`bootstrap`、`folds` 与 `progress_bar` |
| `scripts/` | 仓库级自检与通用文献工具（`repo_check.py`、`paper_reader.py`、`paper_digest.py` 及 `digest_*` 模块） |

`projects/pv_pvod_day_ahead/` 内仅保留本地、被 `.gitignore` 忽略的内容包括：
`data/`（PVOD 处理表与 `public_datasets/` 外部数据归档）、`logs/`、`local_src/`
（`vendor/`、`PVODataset_repo/`、`MATNet_src/`、`zju_pv_power/`、`ltsf_linear_repo/`）、
`literature/papers/`、`literature/text/`、`literature/supplementary/` 以及
`cross_unet_review_pack/`（含出版社原文与译文的本地审查包及本地辅助脚本）。

## 作者与更新

- **Author**: yinlb (yinlb3@foxmail.com)
- 最后更新：2026-12-28

<h3><a href="README.md">English</a> | <strong>中文</strong></h3>
