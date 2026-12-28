# work/pv_public — 当前 PVOD 日前光伏案例

更新：2026-12-28。

这是仓库第一个案例的实施目录。项目整体定位、设计、主结果与限制统一见
根目录 `README_cn.md` 和 `docs/pv_forecast_cn.md`，这里只列本目录的
文件与运行说明，不重复报告全文。

PVOD v5 是当前阶段选用的公开研究数据，不是仓库永久范围。案例脚本与
`config.yaml` 已迁入 `cases/pv_pvod_day_ahead/`，公共指标/bootstrap/切折
函数迁入 `core/`；数据、汇总报告和日志仍保留在 `work/pv_public/`，
`work/pv_public/scripts/` 保留兼容包装层。仅使用公开数据；本地私有数据
与派生物不入库。

## 当前口径

- `business_day_ahead`：训练截止月首 −16 h（上月最后一天 08:00 BJT），
  87 折、105,083 条白天样本、317 个目标日；7 个合法模型，全部不用
  `persist`。旧 104,500 条样本框上的 `embargo3`（98,263 行）与 DLinear、
  `p48` 等探索结果只作历史参考；XGB/RF/OLS14 方法对照、72 h 敏感性
  `embargo3_n105083`（83 折、98,846 行）和 `pvod_lead.py` 已在新框完成。
- 时间与合法性：目标日 `D` 使用 `D−2` 12 UTC 起报的 WRF，在
  `D−1` 08:00–09:00 BJT 业务使用；`t−24h` 功率对白天大部分目标尚
  未观测，故所有含 `persist` 的模型与 persistence 基线撤回。细节见
  主报告第 1 节。
- 环境：Python `>=3.13,<3.14`，允许 CPU 全并行与深度学习 GPU 训练；
  依赖版本下限在根目录 `requirements.txt`，安装由用户自行完成。命令统一使用
  `python -X utf8 ...`。

## 常用命令（仓库根目录）

```bash
python -X utf8 cases/pv_pvod_day_ahead/prepare_data.py --zip <zip路径>
python -X utf8 cases/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 cases/pv_pvod_day_ahead/pvod_lead.py
python -X utf8 cases/pv_pvod_day_ahead/pvod_plot.py --report-dir work/pv_public/reports/business_day_ahead --valid-only
python -X utf8 work/pv_public/scripts/repo_check.py
python -X utf8 work/pv_public/author_rep/run_cases.py
```

`pvod_lead.py` 默认检查 `business_day_ahead` 与 `embargo3_n105083`（见
`config.yaml` 的 `lead_analysis_tags`）。`pvod_forecast.py` 拒绝覆盖
`main`/`sensitivity` 旧诊断目录，除非显式传 `--allow-deprecated`；旧
`main`/`sensitivity` 不得引用。

## 文件

- 案例配置与主脚本已移至 `cases/pv_pvod_day_ahead/`（`config.yaml`、
  `audit_pvod.py`、`prepare_data.py`、`pvod_forecast.py`、`pvod_lead.py`、
  `pvod_plot.py`）；本目录 `scripts/` 下同名文件为兼容包装层，旧命令仍可用。
- `scripts/repo_check.py`：纯标准库语法、JSON 与入库卫生自检（CI 同款）。
- `methods/`：通用方法对照、候选登记、非深度领域基线与论文阅读工具；
  `anen_baseline.py`（AnEn 统一协议适配）、`larson_baseline.py`
  （Larson 2016 NWP-OLS 适配）与 `physical_chain.py`（简化物理链适配）
  写入正式结果目录；2026-12-26 起新增基线分层整理（`bl_diag.py`）、
  MATNet 结果与干预汇总（`sota_eval.py`、`sota_sub.py`、`dayloss_eval.py`）
  以及改进消融脚本（`imp_run.py`、`imp_deep.py`、`imp_feat.py`、
  `feat_deep.py`），均只写新目录、不覆盖既有报告。`methods/method_register.csv`
  是小型元数据表（自研改进候选不登记为领域论文基线）。
- `author_rep/`：PVOD 2021 作者案例的复现与审计；详见其 `README.md`。
- `reports/`：`business_day_ahead/` 为当前主协议汇总；
  `anen_business_day_ahead/`、`larson_business_day_ahead/`、
  `physical_business_day_ahead/` 是 PVOD 统一协议的领域基线结果目录；
  `method_controls_105083/` 是通用方法对照，`embargo3_n105083/` 与
  `lead_analysis/` 是新框敏感性与提前量分析，
  `cross_unet_business_day_ahead/` 是含历史输入的独立对照（不与 NWP-only
  主表混排）；`matnet_nwp_business_day_ahead/` 是 MATNet `fw`-only 纯 NWP
  适配，`matnet_train_only_business_day_ahead/` 与
  `matnet_train_and_val_business_day_ahead/` 是白天损失掩码干预两臂；
  `baseline_synthesis/`、`sota_synthesis/`、`improve_ablation_*`、
  `improve_synthesis/`、`improve_feat_ablation/`、`improve_feat_summary/`
  为三阶段汇总表目录；`embargo3/`、`main/`、`sensitivity/` 等为旧框或旧诊断；
  小型汇总 CSV/JSON 可入库，逐样本预测 parquet 只留本地。
- `data/`（忽略）：原始/处理数据与预测 parquet；不提交。
- `vendor/`、`methods/zju_pv_power/`、`methods/ltsf_linear_repo/`
  （忽略）：本地第三方源码快照，各自保留上游许可，不随仓库分发。
  作者案例需要本地 `vendor/`（pvlib 0.8.1 / pysolar 0.9 / pytz 2026.6）
  与 `refs/PVODataset_repo/`、McClear CSV，详见 `author_rep/README.md`。

## 当前主结果（105,083 条样本框）

| 模型 | nRMSE_cap% (95% CI) |
|---|---:|
| lgbm_full | 12.93 (12.45–13.41) |
| lgbm_phys | 13.49 (13.08–13.90) |
| linear_sw_cosz | 14.15 (13.72–14.59) |
| lgbm_swdown | 14.59 (14.16–15.04) |
| linear_swdown | 14.76 (14.30–15.22) |
| climatology | 18.92 (18.39–19.43) |
| nwp_direct | 19.27 (18.77–19.74) |

来源：`reports/business_day_ahead/summary.json` 与同目录
`bootstrap_nrmse.csv`。完整说明见 `docs/pv_forecast_cn.md`。
