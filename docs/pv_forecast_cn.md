# 项目出发点与日前光伏主协议报告

更新：2026-12-24

> 本文件只记录我们项目自身的出发点、研究原则、主协议结果与主线稳健性检验。
> 关于 Cross-Unet（NC 2026）论文外部核查的独立内容不放在这里（不在本报告中引用）。

## 1. 项目出发点：我们为什么做、坚持什么原则

1. **只用公开数据，做发电侧真实可用的功率预测**
   - 放弃不可公开、质量不可控的私有旧风/光数据，转向公开数据集。
   - 仓库定位为公开数据的可再生能源发电侧预测，当前主线是**短期/日前**；未来**超短期作为独立案例、独立协议**加入。风电与光伏可共用仓库，但**绝不共用协议、不混对比表**。
   - 当前暂用 PVOD v5 作为阶段性数据，不是永久范围；后续可扩展 PVDAQ、SOLETE、DKASC 等公开数据。只有实测观测的数据集必须配同期**实际起报发布**的 NWP 预报，不能用再分析或事后气象观测冒充业务预报输入。
2. **一切特征以真实业务使用时点是否可得为判据**
   - 预测目标日 `D` 时，业务在 `D−1` 上午拿到最新预报并发布日前计划。任何在 `D−1` 业务时点尚未发生、或虽发生但尚未发布的观测/预报场，都不得作为输入。
   - 领域常见的「用事后实测辐照预测同时刻功率」「把事后序列按有效时刻切未来段而不核对起报时间」「为了过滤滞后特征而筛选测试样本」都会高估精度，本项目在设计上明确排除。
3. **先立公平基线，再谈复杂模型增益**
   - 主表优先比较透明的物理/几何特征基线、线性模型与强树模型，以及按统一协议适配的领域论文方法。
   - **通用机器学习/时序模型（XGBoost、RF、OLS 多特征版、通用深度网络等）只作方法对照，不冒充领域业务基线**；所有含未来信息泄漏的诊断（如 0 h 缓冲）一律作废。
4. **协议与指标先于实验固定，结果可追溯**
   - 切分、样本筛选、指标公式、bootstrap 种子固定；指标 float64 计算。
   - 预测明细与中间表只留本地，公开仓库放代码、配置、汇总指标表和复现说明；自有代码 MIT，第三方数据按原许可（PVOD CC BY 4.0）署名。

## 2. 数据与业务时间口径

- **数据**：PVOD v5，ScienceDB DOI [10.11922/sciencedb.01094](https://doi.org/10.11922/sciencedb.01094)；`PVODdatasets_v1.0.zip`（7,983,824 bytes，sha256 `0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e`）。10 个光伏站、15 min 分辨率、北京时间 2018-07-01 至 2019-06-13；原始 271,968 行，去重后 **271,967 行**（缺 1.19% 时隙；station03/05 覆盖仅 153/101 天）。
- **质量边界**：station04 有 1,578 行功率超过 20 MW 铭牌（最高 26.77 MW）；多站出现 `lmd_diffuseirrad > lmd_totalirrad`。LMD 实测气象只用于质检，**不作为模型输入**。
- **数据读取原则**：所有自研实验统一读取本地整理后的 PVOD parquet（`work/pv_public/data/pvod_15min.parquet`），按 `valid_bjt`（UTC+8）对齐，不依赖第三方打包 CSV 的命名或标签。
- **28 h 业务时间链**：目标日 `D` 使用的 WRF 由 `D−2` 12 UTC（北京 `D−2` 20:00）初值起报，预报场约 `D−1` 02:00 BJT 到数，`D−1` 08:00–09:00 BJT 业务使用，覆盖 `D` 日全日。按起报初始化算 lead 为 28–51.75 h（官方 NWP 说明窗口 +28 至 +54 h）；按业务使用时点算是标准日前预报，二者不矛盾。
- **合法性按业务使用时点 `D−1` 08:00 BJT 判定**：对目标日白天时段，`t−24h` 功率对应 `D−1` 白天同一时刻，届时尚未观测，不能作为输入或 persistence 基线。因此全部含 `persist` 的模型与 persistence 基线**永久撤回**；`t−48h` 功率虽已观测，也仅作探索标记、不进主模型。

## 3. 主协议 `business_day_ahead` 与当前主结果

- **滚动切分**：按站-月切分；训练只用 `valid_bjt < train_cut_bjt`（月首 −16 h，即上月最后一天 08:00 BJT），月内后续日沿用同一保守截点。
- **样本框**：**87 折、105,083 条白天测试样本、317 个目标日**，训练天数 31–335。保留 `cosz > cos(85°)`、`y` 非空且模型特征有限的白天行；**不加 `persist.notna()` 过滤**（旧 104,500 样本框仅作历史记录，不混比）。
- **7 个合法主模型**：`lgbm_full`、`lgbm_phys`、`lgbm_swdown`、`linear_sw_cosz`、`linear_swdown`、`nwp_direct`、`climatology`。`lgbm_full` 用 14 特征（7 个 NWP + `cosz`/`hour_sin`/`hour_cos`/`doy_sin`/`doy_cos` + `cs_index` + `temp_cell`）；其余模型只用 NWP 与太阳几何/时间量，不用历史功率、不用 LMD。
- **指标**：`nrmse_cap_pct = 100 × sqrt(mean(((y − ŷ)/cap_mw)^2))`；95% CI 用 2,000 次日历日块 bootstrap（同日各站一起抽，seed 20261222）。白天日均 ACC 只是辅助指标，不等于 `100 − nrmse_cap_pct`。

| 合法模型 | nRMSE_cap% (95% CI) | 定位 |
|---|---:|---|
| **lgbm_full** | **12.93 (12.45–13.41)** | 14 特征强树主模型 |
| lgbm_phys | 13.49 (13.08–13.90) | 物理特征子集树模型（同特征树/线性对照） |
| linear_sw_cosz | 14.15 (13.72–14.59) | NWP 辐照 × 余弦天顶角线性基线 |
| lgbm_swdown | 14.59 (14.16–15.04) | 仅 NWP 辐照树模型 |
| linear_swdown | 14.76 (14.30–15.22) | NWP 辐照线性基线 |
| climatology | 18.92 (18.39–19.43) | 气候态参照 |
| nwp_direct | 19.27 (18.77–19.74) | NWP GHI 直接归一参照 |

- 配对差值：`lgbm_full − linear_sw_cosz` = −1.22 pp（95% CI −1.58 至 −0.85）；`lgbm_phys − linear_sw_cosz` = −0.66 pp（−0.90 至 −0.42）。

## 4. 分层对照结果（领域基线、方法对照与含历史模型分开列，不混排名）

### 4.1 领域论文方法（统一协议适配，明确记录适配项）

- **AnEn（Zhang et al. 2019）**：**14.34%（95% CI 13.88–14.83）**，87 折 / 105,083 行；单站 EDAC、固定原文 Table III 参数不调参（图片表参数定稿前建议目视 PDF 再核一次）。比 `lgbm_full` 高 1.41 pp（CI 1.14–1.69），比 `linear_sw_cosz` 高 0.19 pp（CI −0.17–0.55，不显著）。结果：`reports/anen_business_day_ahead/`。
- **Larson et al. 2016（单站 NWP-GHI OLS 适配）**：**14.24%（95% CI 13.81–14.68）**，87 折 / 105,083 行；`y ~ 1 + nwp_globalirrad + theta_z`（θz 为度），未适配原文 TCDC 与 100 km 空间变体（PVOD NWP 缺字段），预测裁剪 `[0, cap]`。比 `lgbm_full` 高 1.32 pp（CI 0.94–1.69）。结果：`reports/larson_business_day_ahead/`。
- **简化物理链（Mayer & Gróf 2021 固定适配）**：**19.05%（95% CI 18.50–19.58）**，87 折 / 105,083 行；固定简化链（DHI 闭合、Liu-Jordan 转置、NOCT 温度等）无回归纠偏，误差主要来自 NWP 辐照系统偏差。原文 nRMSE 分母是白天平均功率而非容量，不可直接与其原文数值比。结果：`reports/physical_business_day_ahead/`。
- 领域基线登记见 `work/pv_public/methods/method_register.csv`。候选扩展（Persson GBRT、MSTFCN 等）尚未完成统一协议复现，不计入当前对照。

### 4.2 通用方法对照（仅 `method_control`，不是领域基线，105,083 新框）

结果在 `work/pv_public/reports/method_controls_105083/`（独立复算差 0.0，超参沿用对照脚本）：
- RandomForest（3 seeds 预测均值）：**13.77%**（CI 13.31–14.27）；
- XGBoost（3 seeds 预测均值）：**14.07%**（CI 13.54–14.62）；
- OLS14（与 `lgbm_full` 同 14 特征线性回归）：**17.73%**（CI 16.39–19.00）。

未在新框重跑、仅作历史或事后探索的项：DLinear 适配（旧 n=104,467 下 16.74%）、`p48` 与训练天数 gate（事后探索，不入主表）。撤回目录 `reports/main/`（0 h 泄漏缓冲）与 `reports/sensitivity/` 禁止引用。

### 4.3 我方自建的深度模型业务窗口适配对照（不与 NWP-only 主表混排名）

- **Cross-Unet 业务窗口适配版**（在统一业务 cutoff 下，额外输入 cutoff 前 24 h 历史 LMD+功率与目标日 NWP；模型类参数、100 epochs / patience 10 / batch 128 训练上限沿用，但采用固定 lr=1e-4、月滚动切分、业务窗口起点差 40 h，属适配版而非官方复现）：**14.13%（95% CI 13.61–14.63）**，87 折 / 105,083 行（独立复算差 0.0）。比 `lgbm_full` 高 **+1.19 pp**（配对 CI 0.85–1.53，显著更差），与 `linear_sw_cosz`（14.15%）基本持平（差 −0.03 pp，CI −0.46–0.41）。结果：`reports/cross_unet_business_day_ahead/`。

## 5. 训练隔离敏感性与提前量分析（新 105,083 框架下已完成）

### 5.1 72 h 训练 embargo 敏感性（2026-12-24 完成）

- **为什么行数是 98,846 而不是 105,083**：72 h embargo 把训练截止推到月首 −72 h，使最早期 **2018-08 的 4 个站折**训练天数不足 `min_train_days`（31 天）门槛而不满足成折条件，因此为 **83 折、98,846 行**（286 目标日口径随此折集合）。该 98,846 行 **100% 属于主协议 105,083 行**（零外部样本混入），与旧框 `embargo3`（83 折 / 98,263 行）相比多出的 583 行正是去掉 `persist` 过滤新增的合法白天样本。
- **必须与同子集对比，不能拿 98,846 行的 12.48% 直接比 105,083 行的 12.93%**（后者含早期 2018-08 难预测月份，直接比会产生虚假「变好」）。

同一 98,846 行共同样本上的独立重算结果（parquet 与 `metrics_overall.csv` 差 0.0）：

| 模型 | 同子集 16 h embargo | 同子集 72 h embargo | 差值（72h − 16h） |
|---|---:|---:|---:|
| **lgbm_full** | **12.59%** | **12.48%** | **−0.108 pp**（配对日块 bootstrap 95% CI −0.211 至 −0.011） |
| lgbm_phys | 13.29% | 13.39% | +0.099 pp |
| linear_sw_cosz | 14.00% | 14.08% | +0.082 pp |
| linear_swdown | 14.33% | 14.39% | +0.056 pp |
| nwp_direct | 18.88% | 18.88% | 0.000 pp |
| climatology | 18.95% | 19.02% | +0.071 pp |

- **结论**：在样本完全对齐后，把训练隔离收紧到 72 h，主模型 `lgbm_full` 变化仅约 0.11 个百分点（±0.2 pp 内），其他模型变动也都在 ±0.1 pp 左右——**主模型精度基本稳定，不是靠目标日前 16–72 h 的临近训练数据支撑起来的**。
- 目录：`work/pv_public/reports/embargo3_n105083/`（tag 中 `n105083` 指由 105,083 规则筛出，实际行数 98,846）；同子集点值与配对 bootstrap CI 汇总（点值已从两份预测 parquet 独立复算一致）见入库文件 `work/pv_public/reports/embargo3_n105083/same_subset_comparison.json`。

### 5.2 提前量（lead）分析

- 已对 `business_day_ahead` 与 `embargo3_n105083` 重新运行 `pvod_lead.py`（现位于 `cases/pv_pvod_day_ahead/`），正常完成；输出在 `work/pv_public/reports/lead_analysis/`（含两个 tag 的 lead 分布、lead 分组指标、配对 bootstrap 对比与子集敏感性表）。

## 6. 作者案例复核（2021 PVOD 原论文 toy example）

- 官方示例可原样复现：原始 271,968 条、`qc=True` 36,072 条、PV_CLR 峰 16.118 MW、Kpv 最大 1.028，K 中位数等与 notebook 一致（本地兼容补丁后）。
- 审计发现官方 demo 存在日期年份写错、McClear 切片错一天、倾角被 `orientation_strategy` 覆盖、温度风速未传入、`Wh/m²` 当成 `W/m²` 并乘不可追溯常数 135、QC 阈值列误用等问题。修正后定性排序仍在，但「晴天 K≈1」依赖常数 135；原文自称 “a toy example”，**不是预测基准**。
- 详见 `work/pv_public/author_rep/README.md`；McClear CSV 与第三方源码只留本地、不入 Git。

## 7. 限制与下一步主线方向

**当前限制**
1. 数据仅约一年、10 站覆盖不齐，无检修/限电/覆雪记录，尚无外部年份或独立数据集验证；
2. 主协议是 NWP-only 可预报性评估，不是完整业务考核系统；`lgbm_full` 当前领先尚属探索性结果；
3. NWP lead 由公开说明窗口还原，非官方逐行 issue 时间戳；
4. 主指标分母是铭牌容量而非开机/考核容量；DLinear、`p48`、训练天数 gate 等仍是旧框或事后探索，不与 105,083 主表混比。

**下一步主线（按优先级）**
1. 领域基线扩展：优先评估 Persson GBRT / AnEn 变体或轻量领域深度基线（如 MSTFCN）的统一协议适配，明确记录与原文的差异；
2. 公开数据扩展：按同一业务时点判据设计新数据集案例（观测数据配真实历史起报 NWP）；
3. 代码结构已按既定方案迁移（2026-12-24）：自写公共评估在 `core/`（metrics/bootstrap/folds），PVOD 日前案例脚本与 `config.yaml` 在 `cases/pv_pvod_day_ahead/`；离线 wheel 下载与自动补丁脚本在 `scripts/vendor_wheels.py`（不打包 pvlib/pysolar 等第三方源码进仓库）；数据与报告暂仍存于 `work/pv_public/`。后续新数据集案例直接建独立 `cases/<case_name>/`。

## 8. 仓库、许可与复现入口

- 新仓库：`https://github.com/yinlb3/renewable-power-forecasting`（Public；代码 MIT，PVOD 数据 CC BY 4.0，第三方源码快照与 PDF 不入库）。
- 数据准备：`python -X utf8 cases/pv_pvod_day_ahead/prepare_data.py --zip <zip路径>`
- 主实验：`python -X utf8 cases/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16`
- 72 h 敏感性：`python -X utf8 cases/pv_pvod_day_ahead/pvod_forecast.py --tag embargo3_n105083 --embargo-hours 72`
- 提前量分析：`python -X utf8 cases/pv_pvod_day_ahead/pvod_lead.py --tags business_day_ahead,embargo3_n105083`
- 仓库自检：`python -X utf8 work/pv_public/scripts/repo_check.py`
- 文献综述：`docs/pv_forecasting_reviews_2024_2026_cn.md`；本报告详细数字以 `work/pv_public/reports/*/summary.json` 与对应 CSV 为准。

## 9. 候选外部数据集下载画像、与 PVOD 的使用差异与耗时估算（2026-12-24，仅数据准备未做实验）

> 本节只做公开数据下载、字段/单位/时区/缺测画像，以及用 PVOD 已有实测耗时做数据量外推；**未在任何新数据集上训练或评估任何模型**。原始压缩包、解包表、PDF、xlsx、parquet 与权重一律放在 Git 忽略的 `data/public_datasets/` 下，绝不入库；本节引用的可追溯小表在 `work/pv_public/reports/dataset_analysis/`（`dataset_comparison_summary.csv`、`runtime_estimates.csv`、`dataset_profiles_detail.json`、`energyts_provenance_check.json`）。下载与画像脚本：`scripts/fetch_public_data.py`、`scripts/profile_datasets.py`、`scripts/dataset_compare.py`。

### 9.1 下载结果与获取边界（遇 403/验证码/权限审核即停）

| 数据集 | 本地已落盘情况 | 来源与许可 | 状态说明 |
|---|---:|---|---|
| **GEFCom2014 官方包**（含 S 光伏与 W 风电） | `gefcom2014_mmc1.zip` **126.36 MB**（CRC 校验通过） | Elsevier 官方补充材料 `NONAUTHATTACH` 免登录直链；学术竞赛基准（未标 CC，须引 Hong et al. 2016，不公开再分发） | 已下载完成；光伏为内嵌 `GEFCom2014-S_V2.zip` |
| **FETS Dataset** | `FETS_Dataset.zip` **506.20 MB**（MD5 校验通过） | Zenodo `21295408`，CC BY 4.0 | 已下载完成；含 9 类能源序列及 `Weather_OpenMeteo` 协变量 |
| **EnergyTS** | `EnergyEVA_Timeseries_Dataset.zip` **227.02 MB**（MD5 校验通过） | Zenodo `17099628`，CC BY 4.0 | 已下载完成；内含 `solar/{pvod,solete,csg_forecast_competition,mendeley}.parquet` |
| **PVDAQ** | 系统总表 `systems_20250729.csv`、site 表、system 10 长表 Parquet 30 天、system 1430 宽表 31 天、**MW 级 system 14201 2022 全年单文件 CSV（16.15 MB）**等，合计约 **21.8 MB** | OEDI S3 `oedi-data-lake`（匿名公开），CC BY 4.0 | 公开桶免登录无反爬；按元数据全库 CSV 体量约 **1.22 TB**，仅按需抽样下载 |
| **MIPV-NWP-PINN** | `data.rar` **7.68 MB**（MD5 通过，已解包）与 `readme.pdf` | Zenodo `19551487`，CC BY 4.0 | 已解包；原始大文件 `FNL_data.zip`（6.25 GB）与 `wrf.rar`（3.65 GB）未拉 |
| **DKASC** | 仅下载 Zenodo 第三方日聚合镜像 4 个 CSV（共 **0.66 MB**） | 上游官方版权保留（非 CC），镜像标 CC BY | 官方自定义导出表单强制**姓名/邮箱/Google reCAPTCHA**，且条款限制未授权超 **5,000 cells** 分发；未下载官方原始大文件，原始数据不外发 |
| **PIMBN**（Zenodo `25391000`） | 已下载 8.10 MB 包（MD5 通过） | CC BY 4.0 / 代码 MIT | 包里只有代码、`results/` 小表与 `.pt` 权重；README 提到的 `data_interim.zip`（设计矩阵与功率目标）和 `data_raw.zip` **未上传到公开记录**，经 API 核查 `related_identifiers` 为空 |
| **SOLETE** | 未下载 | Figshare / DTU（v4 元数据标 MIT，v3 为 CC BY 4.0） | `api.figshare.com`、`data.dtu.dk` 对脚本均返回 **HTTP 403**，按反爬规则停手交用户浏览器下载。只需下 `parquet/SOLETE_Pombo_60min_v4.parquet`（**1.20 MB**）或 `5min`（**12.37 MB**），不要下 4 GB 全包 |
| 备选排除项 | — | — | `PVOutput & DWD ICON-EU`（Zenodo `25399821`）为 **restricted**（需机构邮箱申请 + PVOutput 商业订阅），已跳过；`SDWPF` 气象为 **ERA5 再分析**（非 NWP），排除 |

### 9.2 与 PVOD 在使用上的核心区别

| 维度 | PVOD v5 | 新数据集情况与使用陷阱 |
|---|---|---|
| **气象是否真是业务 NWP** | 7 个 `nwp_*` 为 WRF 区域预报，业务在 `D−1` 上午使用，起报规则明确（lead 28–51.75 h） | **GEFCom2014-S**：12 个 `VAR` 为 ECMWF NWP，但按目标时刻预对齐、**无 `run_time` 列**，午夜发布的时区/lead 无表内字段可核。**FETS**：三类混放——`_ecmwf_single_runs` 有真 `run_time` 与 `lead_hours`（0–239 h）但每个坐标仅约 1.5–2 个月起报窗口；`_era5_full` 是 **ERA5 再分析**；`_histfc_full` 是 Open-Meteo **短 lead 拼接历史预报**（做日前会高估技巧）。**MIPV**：作者自跑 WRF 由 **FNL 分析场**驱动初边界，偏事后模拟且表内无 `run_time`。**PVDAQ/DKASC/SOLETE** 本身**完全没有 NWP**，做 NWP-based 必须另配同期预报 |
| **目标定义、单位与容量** | `power` 为 MW，有铭牌 `cap_mw` 与 `Array_Tilt` | **GEFCom** `POWER` 为 **0–1 容量因子**，无 MW 与容量；**FETS** 德/丹/法 `Solar` 为**全国聚合 MW**，竞赛簇为 **30min 电量 MWh**；**EnergyTS** `avg_power` 已归一化为 `power/cap`（实测 100% 吻合）；**PVDAQ** 功率单位逐站不同（W 或 kW），**`calc_scale` 缩放不能漏乘**（system 1430 的 AC 列 `calc_scale=2000`，乘后与 DC 功率中位比值 **1.019**，不乘会差 2000 倍）；**MIPV** `PVW` 列最大值约 79 但单位标注不清；**PIMBN** 目标是实测 GHI 经物理链推算的 `irradiance-derived` 功率（作者明写非实测功率） |
| **坐标、几何与白天掩码** | 有经纬度可精确算 `cosz`、`cs_index` 并筛 `cosz>cos85°` | **GEFCom** 站点匿名无经纬度，无法精确复算 `cosz`（只能考虑用 `VAR178` TSR 或云量做昼间掩码，特征口径偏离 `lgbm_full`）；**PVDAQ** 有经纬度但大量小站只有功率+电学通道 |
| **时间戳与时区** | `valid_bjt` 明确北京时间 UTC+8，15 min | **EnergyTS** `datetime` 是**无时区后缀的 UTC 字符串**（加 8 h 才能与 PVOD `valid_bjt` 对齐）；**PVDAQ** `systems` 时区字段混杂（`America/...`、`PST8PDT`、数字 `'7'/'8'`），宽表有的只有 `measured_on`、有的只有 `utc_measured_on`；GEFCom `TIMESTAMP` 形如 `1:00` 不补零，凌晨 `01:00` 功率可达 0.754，需核对时间标签基准 |
| **列名、缺测与文件布局** | 清洗后单张 parquet，空值明确 | **EnergyTS 重大列名陷阱**：对 `solar/pvod.parquet` 与本地 PVOD 做数值取证（时差 +8 h 对齐），**`ghi` = `nwp_globalirrad`（100% 吻合），`dhi` 实际 = `nwp_directirrad`（法向直射 DNI，100% 吻合，并非散射 DHI！）**；且 EnergyTS 把 PVOD 的 NWP `ghi` 和 SOLETE 的实测 `ghi`（kW/m²）放在同名 `ghi` 列下，最大值差约 1000 倍（956.6 vs 1.035）。**PVDAQ** 存在三种布局/命名（Hive 按日小 CSV、按年单大 CSV、长表 Parquet；列名有 `ac_power__5074` 也有硬件 ID `ac_power_inv_28678`），含 **`-99999` 哨兵缺测值**和坏值（14201 逆变器温度中位 **−50°C**；14201 GHI 缺失 **43.26%**）。**GEFCom** 的 `benchmark{k}.csv` 是 0.01–0.99 分位数基准提交**不是实测真值**，测试真值要拼下一 Task 的 `train{k+1}.csv` |
| **样本量与成折可行性** | 10 站、约一年、87 折 / 105,083 白天点 | **MIPV** 实测功率表只有 **2020-06-02~07-30（879 小时，缺测 5.57%）**，按 PVOD `min_train_days` 月滚动规则**几乎无折可成**。**EnergyTS** `pvod` 只是 **59 个站-月片段**（142,085 个 15min 点，覆盖 12 个月里的部分站-月），为时序基础模型零样本评测切片，非完整电站连续年序列。**PVDAQ** 公开 1,860 个独立站中**仅 10 个容量 ≥1 MW**、**1,456 个只有 2 个传感器通道**（多为住宅小系统，中位容量 7.25 kW），选站空间比想象窄。**DKASC** 本地日聚合镜像把 5min 压成日均，丢失日内曲线，且自带 `Next Power` 列（只能当标签，绝不能当输入）。**SOLETE** 仅 1 个 10 kW 微型光伏（与 MW 级差 3 个量级），单位是 `kW` 与 `kW/m²`，压力列仅 1 天有效，且 **2018–2019 时段不在 AWS GFS（实测约 2021-06 起）与 Open-Meteo 主流 NWP 存档覆盖内**，配 NWP 是最硬卡点 |
| **外配 NWP 可用存档（如需给无 NWP 数据集配气象）** | PVOD 自带 WRF 不用外配 | **AWS `noaa-gfs-bdp-pds`（GFS 0.25°）**：免登录 S3 实测约 **2021-06 起**有货（注意旧桶 `noaa-gfs-pds` 已废弃且实测为空，NOMADS 只保留近约 10 天，NAM 已于 2026-11-03 退役）；可按 `.idx` 做 HTTP Range 只抽 `DSWRF/TMP/TCDC` 等变量（每时效几十到几百 KB），不必下整个 ~536 MB GRIB。适用 **PVDAQ 2021-06 后站点**或 **DKASC 2021 下半年后时段**；不覆盖 SOLETE 2018–2019 或 DKASC 早期年份（NCEI 历史 GFS 当前迁移期目录实测 404，MARS 需账号） |

### 9.3 用已有实测耗时估算新数据集运行成本（纯推算，不实验）

**PVOD 实测耗时锚点**（3070 Ti Laptop GPU + 当前 CPU，`ml` 环境）：
- 主表 7 个模型（3 LGBM + 线性/气候态等）87 折累计 `elapsed_sec` = **44.8 s**（累计训练行 **629,183**，平均每折训练 **7,232** 行）；`embargo3_n105083` 83 折为 103.6 s。
- 领域非深度基线：AnEn 87 折累计 **2.2 s**；Larson OLS 累计 **0.16 s**；物理链为前向计算（分钟级以内）。XGBoost/RF（3 seeds）+ OLS14 方法对照总耗时 **503.66 s**。
- 深度模型：Cross-Unet 业务窗口适配 87 折累计单折训练评估 **13,788.5 s（3.83 h）**，均值 **158.49 s/折**（早停平均实跑 18.82 epochs；注意 `wall_clock_sec_total_session=2912.6s` 只是断点续跑最后一段会话墙钟，不能当全量总机时）。MATNet `fw`-only 实测代表 4 折（第 0/30/60/86 折）5 epochs 均值：**S96-B16（日步长、batch=16）为 1.307 s/折**（含模型初始化预热），**S24-B128（6h 步长、batch=128）为 2.055 s/折**。

**按新数据集数据量与成折规模外推**（下表为中值，括号内为低–高区间；假设滑窗序列长度与早停动力学与 PVOD 锚点相近、CPU 按总训练行数线性外推；实际机时随特征数、滑窗步长、批次大小、序列长度和收敛轮数波动很大）：

| 数据集规模场景（假设折数） | LGBM 7 模型 CPU（中值） | Cross-Unet 量级 GPU（早停均值约 19 ep，中值区间） | MATNet `fw` 200 epochs GPU（中值区间） |
|---|---:|---:|---:|
| **GEFCom2014-S**（3 站、1h，按官方 15 个月任务×3 ≈ **45 折**） | ~8 s（5–19 s） | **~2.6 h**（1.8–4.1 h） | **~45 min**（27–112 min） |
| **FETS 竞赛 PV 簇**（单簇 30min 序列，套 cutoff 规则假设 **30 折**） | ~18 s（11–44 s） | **~2.5 h**（1.8–4.0 h） | **~30 min**（18–75 min） |
| **PVDAQ 筛选 20 个多通道站**（假设 15min、每站约 2 年有效，约 **240 折**） | ~154 s（1.5–6.4 min） | **~10.7 h**（7.5–17.0 h） | **~4.0 h**（2.4–10.0 h） |
| **MIPV**（单站 1h 仅 60 天，硬套规则最多约 **1 折**） | <0.1 s | **<1 min** | **~1 min**（0.6–2.5 min）——但**统计上无意义，不建议成案例** |
| **DKASC 原始 5min 单场**（假设通过版权同意后用约 **96 折**） | ~3 min（1.8–7.5 min） | **~12.5 h**（8.8–20.0 h） | **~1.6 h**（1.0–4.0 h） |

- 读表注意：表格类（LGBM/线性）在 PVOD 规模下本来就是几十秒量级，**新数据集的瓶颈几乎都在数据清洗/NWP 对齐（尤其无内嵌 NWP 的数据）和深度模型 GPU 机时**；SOLETE 若只做 1 小时分辨率（60min 仅 10,969 行）规模比 PVOD 更小，CPU 模型跑完只需数秒到数十秒，但它缺 NWP 且不是 MW 级电站。
- 若 MATNet 改用更密的滑窗（如 1h 步长 `step=4` 而非日步长 `step=96`），单折 epoch 实测时间上升约 5–8 倍，上表 MATNet 机时需相应乘倍数放大。

### 9.4 当前结论与后续选项

1. 若未来要在新数据上继续 **NWP-based 日前预测**，**自带 ECMWF NWP 且最容易立协议的是 GEFCom2014-S**（已完整在本地，126 MB），但须为“无经纬度/无容量 MW/0–1 标幺目标/无 `run_time` 列/J·m⁻² 累积辐射”专门写一套独立协议，**不与 PVOD 结果混表**。
2. 若追求“MW 级单站功率 + 明确起报时刻（可复刻 `D−2 12 UTC` 规则）”，路线是 **PVDAQ（严筛多通道研究级系统 + 2021–2022 以后时段）+ AWS `noaa-gfs-bdp-pds` GFS 按 `.idx` Range 抽取**，数据与 NWP 许可均干净，但前期单位/时区/站点筛选工程量最大。
3. SOLETE 与 DKASC 原始 5min 若要用，需要先由用户完成浏览器下载（SOLETE）与版权许可确认（DKASC）；本轮不做任何新数据集实验。
