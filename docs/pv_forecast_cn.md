# 可再生能源功率预测研究（当前案例：PVOD 日前光伏）

更新：2026-12-23

## 0. 项目定位与设计

- 仓库名：`renewable-power-forecasting`。旧名 `cluster_wind_power` 只是历史沿用；
  本地目录名由用户后续自行改。
- 定位：公开数据、发电侧的新能源功率预测。当前主线是**短期/日前**；
  未来超短期作为**独立案例、独立协议**加入。风光共用仓库，但不混协议、
  不混对比表。
- 已定但**尚未迁移**的目录设计：NASA SuryaBench 式多案例结构——
  根 `core/` 放自写公共评估函数（`metrics`、`bootstrap`、`folds`），
  `cases/<case_name>/` 放自包含案例；计划示例包括
  `cases/pv_pvod_day_ahead/`，未来可加
  `cases/pv_pvod_ultra_short_term/` 与 `cases/wind_<dataset>/`。
  首次提交前的最小准备**保留现有 `work/pv_public/` 结构**，暂不迁移、
  不写 `core/`。
- 数据范围：只用公开数据，任何本地私有数据及其派生表绝不入库。
  **PVOD v5 是当前阶段选用的研究数据，不是仓库的永久范围。** 后续可换用
  其他公开数据（如 PVDAQ、SOLETE、DKASC）；只有观测的数据需另配当年
  实际起报的 NWP，不能用再分析代替。更换数据或增加风光/超短期案例时，
  各自建立独立协议与结果表，不混比。
- 许可：自有代码 MIT；PVOD 数据 CC BY 4.0（Yao et al., *Solar Energy*
  230 (2021) 122–130）。第三方源码快照、McClear 输入与论文 PDF 只留
  本地、不入 Git；仓库不打包第三方源码。

## 1. 当前数据与时间口径

- 数据：PVOD v5，ScienceDB DOI
  [10.11922/sciencedb.01094](https://doi.org/10.11922/sciencedb.01094)；
  文件 `PVODdatasets_v1.0.zip`，7,983,824 bytes，sha256
  `0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e`。
  10 个光伏站、15 min、北京时间 2018-07-01 至 2019-06-13。
- 原始 271,968 行；station00 有 1 条重复时间戳，去重后 **271,967 行**。
  应有 275,232 个时隙，缺 3,265 个（1.19%），最长连续缺 144 h；
  station03、station05 仅 153、101 天。
- 质量告警：station04 有 1,578 行（4.72%）功率高于 20 MW 铭牌，最高
  26.77 MW；多站出现 `lmd_diffuseirrad > lmd_totalirrad`。LMD 观测只用于
  质检，**不作为模型输入**。
- 数据准备：先在 ScienceDB 网页下载一次 zip，再运行
  `python -X utf8 work/pv_public/scripts/prepare_data.py --zip <zip路径>`；
  校验、解压与审计全自动，生成 `work/pv_public/data/pvod_15min.parquet`
  和本地体检表。原始数据与 parquet 不入 Git。
- **28 h 业务时间链**：目标日 `D` 的 WRF 由 `D−2` 12 UTC
  （北京 `D−2` 20:00）的 ECMWF 初值起报；预报场约 `D−1` 02:00 BJT
  到数，在 `D−1` 08:00–09:00 BJT 业务使用，报 `D` 日全日。按模式
  初始化算，lead 为 28–51.75 h（官方补充材料窗口 +28 至 +54 h）；
  按业务使用时点算，它是标准日前预报，两者不矛盾。
- **合法性按业务使用时点 `D−1` 08:00 BJT 判定**：对目标日白天 08:00 后
  的时刻，`t−24h` 功率落在 `D−1` 同时刻，届时尚未发生，不能全天作为
  特征或 persistence 基线。因此所有含 `persist` 的模型与 `persistence`
  基线全部撤回、不再训练或输出；`t−48h` 功率在 `D−1` 08:00 前已观测，
  只作为后置探索特征。
- lead 由 2026 Nature Communications 论文 Supplementary Note 2 与数据
  时块起点还原；原始站文件没有逐行 issue/lead 时间戳。

## 2. 主协议与当前结果

- 唯一主协议 `business_day_ahead`：按站-月滚动；训练只用
  `valid_bjt < train_cut_bjt`，`train_cut_bjt` 为月首 −16 h
  （上月最后一天 08:00 BJT）；月内后续日沿用同一截点，偏保守。
- 当前样本框：**87 折、105,083 条白天样本、317 个目标日**，训练天数
  31–335。保留 `cosz > cos(85°)`、`y` 非空且模型特征有限的白天行；
  **已取消 `persist.notna()` 过滤**（旧框 104,500 条仅作历史对照）。
- 7 个合法模型：`lgbm_full`、`lgbm_phys`、`lgbm_swdown`、
  `linear_sw_cosz`、`linear_swdown`、`nwp_direct`、`climatology`。
  `lgbm_full` 用 14 个特征（7 个 NWP + `cosz`/`hour_sin`/`hour_cos`/
  `doy_sin`/`doy_cos` + `cs_index` + `temp_cell`）；其余模型只用
  NWP、太阳几何/时间量，不用历史功率、不用 LMD 实测气象。
- 主指标：`nrmse_cap_pct = 100 × sqrt(mean(((y − ŷ) / cap_mw)^2))`，
  逐样本按本站铭牌容量 MW 归一化；95% CI 为按日历目标日整块重采样
  2,000 次的 block bootstrap（同日 10 站一起抽，seed 20261222）。
  白天日均 ACC 是另一辅助口径，不是 `100 − nrmse_cap_pct`，也不是电网
  全天 96 点考核 ACC。
- 运行：`python -X utf8 work/pv_public/scripts/pvod_forecast.py
  --tag business_day_ahead --embargo-hours 16`；结果写入
  `work/pv_public/reports/business_day_ahead/summary.json` 及同目录汇总
  CSV（预测 parquet 只留本地）。

| 合法模型 | nRMSE_cap% (95% CI) |
|---|---:|
| lgbm_full | 12.93 (12.45–13.41) |
| lgbm_phys | 13.49 (13.08–13.90) |
| linear_sw_cosz | 14.15 (13.72–14.59) |
| lgbm_swdown | 14.59 (14.16–15.04) |
| linear_swdown | 14.76 (14.30–15.22) |
| climatology | 18.92 (18.39–19.43) |
| nwp_direct | 19.27 (18.77–19.74) |

- `lgbm_full − linear_sw_cosz` = −1.22 pp（95% CI −1.58 至 −0.85）；
  `lgbm_phys − linear_sw_cosz` = −0.66 pp（−0.90 至 −0.42）；
  `lgbm_swdown − linear_swdown` = −0.17 pp（−0.27 至 −0.06）。
  `lgbm_full` 比 `linear_sw_cosz` 多 12 个特征，不是纯算法对照；同特征
  对照看 `lgbm_phys` vs `linear_sw_cosz`、`lgbm_swdown` vs
  `linear_swdown`。

## 3. 历史口径与未重跑项

- 2026-12-23 之前的主协议用旧样本框 **104,500 条**；取消 `persist.notna()`
  后为 105,083 条。旧框上的下表与全部方法对照**未在新框重跑**，只作
  历史参考，不能与上表混比或作差。
- 旧框 `embargo3`（训练截止月首 −72 h）：83 折、98,263 条、286 个目标日；
  `lgbm_full` 12.45%（12.00–12.92），其余模型旧值见
  `work/pv_public/reports/embargo3/summary.json`。该目录与
  `reports/main/`、`reports/sensitivity/` 均为旧框/旧协议结果；`main`
  是 0 h 缓冲泄漏诊断，已作废，禁止引用。
- 旧框上的通用方法对照/探索（非领域基线）：XGBoost 14.06%、
  RandomForest 13.84%、DLinear 外生适配 16.74%（n=104,467，少 1 个站-日
  的 33 条样本）、同 14 特征 OLS 17.50%、`lgbm_full_p48` 12.88%。
  这些都是单种子/事后探索或未在论文原设置下复现的结果，不构成改进结论。
  PatchTST 仅完成 1 epoch CPU 烟测（约 20 min/epoch），不是复现结果；
  TimesNet/TimeMixer 暂缓。
- **领域论文（field-paper）基线尚未复现（当前为 0）**，是第一优先级。
  通用 ML/时序模型只能算方法对照；`persist48`、训练天数 gate 等自定义
  调整只能算事后探索，须独立时段或外部数据验证。

## 4. 作者案例复核（2021 PVOD 论文）

- 官方示例能原样复现：原始 271,968 条、`qc=True` 36,072 条、PV_CLR 峰
  16.118 MW、Kpv 最大 1.028；2019-03-17/18 的 K 中位 0.940/0.343 等与
  notebook 一致（环境兼容补丁后）。
- 审计发现官方 demo 有日期写成 2018、McClear 切片错一天、倾角被
  `orientation_strategy` 覆盖、温度风速未传入、McClear 15 min 积分单位
  `Wh/m²` 当成 `W/m²` 并手工乘 135、QC 阈值误用 `lmd_diffuseirrad` 等
  问题。改正后定性排序仍在，但“晴天 K≈1”依赖 135 这个不可追溯的缩放；
  原文也自称 “a toy example”。该案例不是训练/测试预测基准。
- 输入、兼容补丁与逐项复核见 `work/pv_public/author_rep/README.md` 及
  本地 `reports/` 下汇总；McClear 三份 CSV 与作者源码快照只留本地、
  不入 Git（缺失时 `run_cases.py` 给出提示）。

## 5. 限制

1. 数据仅约一年（2018-07 至 2019-06），10 站起止不一，station03/05 覆盖
   很短；无检修/限电/覆雪等记录，station04 有超容量与异常 LMD 读数；
   没有后续年份或外部数据集验证。
2. 主协议是 NWP-only 可预报性评估，不是完整业务日前系统；结果属探索性、
   未预注册，`lgbm_full` 排名第一不能当成对领域方法的已证优势。
3. lead 为还原值，不是官方逐行 issue 时间；`embargo3`、方法对照与探索
   数字尚未在新样本框重跑。
4. 主表分母是铭牌容量，不是官方开机容量或考核容量；ACC 类指标只是辅助。

## 6. 复现入口

环境与完整命令见根目录 `README.md` / `README_cn.md`；仓库自检：
`python -X utf8 work/pv_public/scripts/repo_check.py`。

- 数据准备：`work/pv_public/scripts/prepare_data.py`
- 主实验：`work/pv_public/scripts/pvod_forecast.py`
- lead 分析：`work/pv_public/scripts/pvod_lead.py`（本次未重新生成）
- 作图：`work/pv_public/scripts/pvod_plot.py`
- 作者案例：`work/pv_public/author_rep/run_cases.py`
- 文献综述：`docs/pv_forecasting_reviews_2024_2026_cn.md`
