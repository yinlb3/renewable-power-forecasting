# work/pv_public — 当前 PVOD 日前光伏案例

更新：2026-12-24。

这是仓库第一个案例的实施目录。项目整体定位、设计、主结果与限制统一见
根目录 `README_cn.md` 和 `docs/pv_forecast_cn.md`，这里只列本目录的
文件与运行说明，不重复报告全文。

PVOD v5 是当前阶段选用的公开研究数据，不是仓库永久范围；当前目录结构
`work/pv_public/` 也是首次提交前的临时布局，尚未迁移到已定的
`core/` + `cases/<case_name>/` 多案例结构。仅使用公开数据；本地私有
数据与派生物不入库。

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
python -X utf8 work/pv_public/scripts/prepare_data.py --zip <zip路径>
python -X utf8 work/pv_public/scripts/pvod_forecast.py --tag business_day_ahead --embargo-hours 16
python -X utf8 work/pv_public/scripts/pvod_lead.py
python -X utf8 work/pv_public/scripts/pvod_plot.py --report-dir work/pv_public/reports/business_day_ahead --valid-only
python -X utf8 work/pv_public/scripts/repo_check.py
python -X utf8 work/pv_public/author_rep/run_cases.py
```

`pvod_lead.py` 默认检查 `business_day_ahead` 与 `embargo3_n105083`（见
`config.yaml` 的 `lead_analysis_tags`）。`pvod_forecast.py` 拒绝覆盖
`main`/`sensitivity` 旧诊断目录，除非显式传 `--allow-deprecated`；旧
`main`/`sensitivity` 不得引用。

## 文件

- `config.yaml`：路径与协议阈值（显式键）。
- `scripts/audit_pvod.py`：原始站 CSV 解析、去重、时区转换、特征与体检。
- `scripts/prepare_data.py`：校验下载的 V5 zip、安全解压、调用体检。
- `scripts/pvod_forecast.py`：站-月滚动预测；只训练/评估/输出 7 个合法模型。
- `scripts/pvod_lead.py`：还原 lead、分层、子集与超容量敏感性。
- `scripts/pvod_plot.py`：nRMSE 柱状图（默认主协议目录）。
- `scripts/pvod_sensitivity.py`：旧 `main` 泄漏诊断脚本，仅历史存档用。
- `scripts/repo_check.py`：纯标准库语法、JSON 与入库卫生自检（CI 同款）。
- `methods/`：通用方法对照、候选登记、非深度领域基线与论文阅读工具；
  `anen_baseline.py`（AnEn 统一协议适配）、`larson_baseline.py`
  （Larson 2016 NWP-OLS 适配）与 `physical_chain.py`（简化物理链适配）
  写入正式结果目录，`larson_baseline.py` 与 `control_rerun.py` 使用
  `progress_bar.py`；其余多数早期方法对照属于旧样本框只作历史参考。
  `methods/method_register.csv` 是小型元数据表。
- `author_rep/`：PVOD 2021 作者案例的复现与审计；详见其 `README.md`。
- `reports/`：`business_day_ahead/` 为当前主协议汇总；
  `anen_business_day_ahead/`、`larson_business_day_ahead/`、
  `physical_business_day_ahead/` 是 PVOD 统一协议的领域基线结果目录；
  `method_controls_105083/` 是通用方法对照，`embargo3_n105083/` 与
  `lead_analysis/` 是新框敏感性与提前量分析，
  `cross_unet_business_day_ahead/` 是含历史输入的独立对照（不与 NWP-only
  主表混排）；`embargo3/`、`main/`、`sensitivity/` 等为旧框或旧诊断；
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
