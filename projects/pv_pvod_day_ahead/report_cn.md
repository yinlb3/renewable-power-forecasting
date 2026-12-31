# 项目出发点与日前光伏主协议报告

更新：2026-12-29（子项目自包含目录迁移收口、交叉引用与训练门槛表述勘误）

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
- **数据读取原则**：所有自研实验统一读取本地整理后的 PVOD parquet（根目录共享路径 `data/pvod/pvod_15min.parquet`，本地 Git 忽略），按 `valid_bjt`（UTC+8）对齐，不依赖第三方打包 CSV 的命名或标签。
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

- **AnEn（Zhang et al. 2019）**：**14.34%（95% CI 13.88–14.83）**，87 折 / 105,083 行；单站 EDAC、固定原文 Table III 参数不调参（Table III 图片参数已于 2026-12-25 渲染 PDF 第 7 页目视核对为 EDAC NAM 行一致）。比 `lgbm_full` 高 1.41 pp（CI 1.14–1.69），比 `linear_sw_cosz` 高 0.19 pp（CI −0.17–0.55，不显著）。结果：`reports/anen_business_day_ahead/`。
- **Larson et al. 2016（单站 NWP-GHI OLS 适配）**：**14.24%（95% CI 13.81–14.68）**，87 折 / 105,083 行；`y ~ 1 + nwp_globalirrad + theta_z`（θz 为度），未适配原文 TCDC 与 100 km 空间变体（PVOD NWP 缺字段），预测裁剪 `[0, cap]`。比 `lgbm_full` 高 1.32 pp（CI 0.94–1.69）。结果：`reports/larson_business_day_ahead/`。
- **简化物理链（Mayer & Gróf 2021 固定适配）**：**19.05%（95% CI 18.50–19.58）**，87 折 / 105,083 行；固定简化链（DHI 闭合、Liu-Jordan 转置、NOCT 温度等）无回归纠偏，误差主要来自 NWP 辐照系统偏差。原文 nRMSE 分母是白天平均功率而非容量，不可直接与其原文数值比。结果：`reports/physical_business_day_ahead/`。
- 领域基线登记见 `projects/pv_pvod_day_ahead/method_controls/method_register.csv`。候选扩展说明（2026-12-26 文献全文核实更新）：
  - **Persson et al. 2017（GBRT，`10.1016/j.solener.2017.04.066`）经全文核实不属日前 NWP-only 任务，正式移出日前基线候选**：原文做的是 **1–6 h 逐小时短临预测**（JMA MSM `k=1..6`），核心输入是最近功率 `Y_t, Y_{t-1}, Y_{t-2}`、同刻滞后 `Y_{t-24+k}`（对我方 `D−1` 08:00 截点的午后目标点尚未观测，属越界输入）和分层云量/降水 NWP（PVOD 7 个 NWP 列无云量、无降水）；原文还在测试集上选 ARX 遗忘因子。此前将其列为日前候选系未通读全文的误判，现予纠正；其小树（终节点 4–8）、低学习率（0.01–0.07）区间仅作为后续树模型正则化文献先验参考（摘抄见 `projects/pv_pvod_day_ahead/literature/reading_notes/persson-2017-gbrt.md`）。
  - 其余无官方代码候选（MSTFCN、PTFNet、CDG）未完成统一协议复现，不计入当前对照。
- **MATNet `fw`-only 纯 NWP 领域深度适配（Tortora et al. 2026，2026-12-26 完成全量）**：**14.98%（95% CI 14.53–15.42）**，87 折 / 105,083 行（角色 `field_sota_nwp_only_adaptation`，纯 NWP 输入故列于 4.1 领域适配层，**不改动第 3 节 7 主模型表**）。只启用官方 `MATNet` 的未来天气支路（对应官方 `branch_ablation` 仅 `wx_forecast` 的原生模式），用 7 个真实 WRF NWP 列替换原文 33 维未来实测代理，固定原文 200 epochs 预算。比 `lgbm_full` 高 **+2.05 pp**（CI +1.73~+2.35，显著更差），比 `linear_sw_cosz` 高 **+0.82 pp**（CI +0.42~+1.22，显著更差）；其中含训练塌缩放大，同子集剔除塌缩折后仍只是与线性锚点持平（归因与公平同子集检验见 **4.3 节**）。结果：`projects/pv_pvod_day_ahead/reports/matnet_nwp_business_day_ahead/`。

### 4.2 基线层综合整理与逻辑链条（2026-12-26，已完成实验数据归纳）

**数据与核验**：本阶段只在 PVOD v5 上分析。基线层已在官方 V5 zip（sha256 `0f726b…883e`）上完成本地缓存重建与主协议复现核对：87 折、105,083 白天行、317 目标日完全一致，7 个主模型 `nrmse_cap_pct` 与入库 `summary.json` 最大绝对差 **0.0**。各领域适配与对照直接引用已入库的 `summary.json`、指标 CSV 与配对 bootstrap 表。分层总表与诊断脚本（`projects/pv_pvod_day_ahead/bl_diag.py`）输出在 `projects/pv_pvod_day_ahead/reports/baseline_synthesis/`，主报告只合并分层表，**不把含历史输入、通用方法对照混入同一排名**。

| 分层 | 模型 | nRMSE_cap% (95% CI) | 输入与定位 |
|---|---|---:|---|
| 主表 7 模型 | **lgbm_full** | **12.93 (12.45–13.41)** | 7 NWP + 5 时间几何 + `cs_index` + `temp_cell`（14 特征） |
| 主表 7 模型 | lgbm_phys | 13.49 (13.08–13.90) | 仅 NWP GHI + `cosz` 树模型 |
| 主表 7 模型 | linear_sw_cosz | 14.15 (13.72–14.59) | `GHI + cosz` 线性锚点 |
| 主表 7 模型 | lgbm_swdown | 14.59 (14.16–15.04) | 仅 NWP GHI 树模型 |
| 主表 7 模型 | linear_swdown | 14.76 (14.30–15.22) | 仅 NWP GHI 线性 |
| 主表 7 模型 | climatology | 18.92 (18.39–19.43) | cutoff 前训练期同 `tod` 均值（无测试均值泄漏） |
| 主表 7 模型 | nwp_direct | 19.27 (18.77–19.74) | `cap × NWP GHI / 1000` 无校准参照 |
| 领域适配（4.1） | Larson 2016 OLS 适配 | 14.24 (13.81–14.68) | `GHI + θz(度)` OLS（naive 单格点变体） |
| 领域适配（4.1） | AnEn (Zhang 2019) | 14.34 (13.88–14.83) | 单站 EDAC 相似检索（DHI 闭合、Table III 图像参数已目视核对） |
| 领域适配（4.1） | 简化物理链 | 19.05 (18.50–19.58) | 固定物理转换零拟合（部分适配，非 32,400 链全复现） |
| 通用方法对照（4.4） | RF（3 seeds 均值） | 13.77（仅作方法对照） | 同 14 特征通用超参，非领域基线 |
| 通用方法对照（4.4） | XGBoost（3 seeds 均值） | 14.07（仅作方法对照） | 同 14 特征通用超参，非领域基线 |
| 通用方法对照（4.4） | OLS14 | 17.73（仅作方法对照） | 与 `lgbm_full` 同 14 特征线性 OLS |
| 含历史输入单独表（4.5） | Cross-Unet 适配版 | 14.13 (13.61–14.63) | 额外用 cutoff 前 24 h LMD+功率，**不与 NWP-only 混排名** |

**逻辑链条（从基线形态到误差来源再到增益边界）**：

1. **业务时点合法性决定日前基线的形态，而非沿用短临持续法**（Zhang et al. 2015, *Solar Energy* 122:804–819, `10.1016/j.solener.2015.09.047`；Yang et al. 2020, *Solar Energy* 210:20–37, `10.1016/j.solener.2020.04.019`）。短临持续法精度高依赖紧贴当前实测功率 `P(t)`，而 `D−1` 08:00 BJT 对 `D` 日白天目标取 `t−24h` 功率大部分尚未观测，故撤回 persistence；领域公认的日前参照应回到 **NWP+物理链**（物理链 19.05%、`nwp_direct` 19.27%）与 **NWP 最小二乘偏差校正/映射**（Larson 14.24%、`linear_sw_cosz` 14.15%），Yang 2020 指出内部测试均值气候态含测试信息不可作在线模型，故本报告 `climatology` 只用训练期均值。
2. **增益来自「太阳几何非线性交互 + 多维 NWP 组合」，而不是堆特征数量或换学习器名字**：
   - 单 GHI 线性 `linear_swdown`（14.76%）加 `cosz` 后降至 14.15%（配对差 −0.61 pp，95% CI −0.84~−0.37）；**只把 GHI 换成非线性树（`lgbm_swdown` 14.59%）反而输给带 `cosz` 的线性模型**（差 +0.44 pp，CI +0.20~+0.67），证明几何位置项不可省；
   - 在 `GHI + cosz` 上引入非线性树（`lgbm_phys` 13.49%）比线性锚点好 **−0.66 pp**（CI −0.90~−0.42）；再补全其余 12 个特征到 `lgbm_full` 再到 12.93%，比 `lgbm_phys` 再好 **0.56 pp**（CI 0.31–0.81）、比线性锚点共好 **−1.22 pp**（CI −1.58~−0.85）；
   - **Larson OLS 与线性锚点同层验证**：Larson 14.24% 与 `linear_sw_cosz` 14.15% 的配对差仅 **+0.09 pp**（95% CI +0.06~+0.13），同属 `NWP GHI + 角度项` 线性映射族；
   - **OLS14 反证**：同样 14 个特征直接做 OLS 得到 **17.73%**（比 `lgbm_full` 差 +4.77 pp，CI +3.63~+6.00，比 `linear_sw_cosz` 也差 +3.54 pp），原因是 `cs_index = GHI/(1361·cosz)` 与 GHI/cosz 强非线性共线耦合，纯线性无法解析物理交互；
   - **通用树对照与领域方法位置**：RF（13.77%）与 XGBoost（14.07%）相对 `linear_sw_cosz` 的配对差 95% CI 均跨 0（−0.38 [−0.79, +0.03]、−0.08 [−0.56, +0.40]），却显著输给 `lgbm_full`（分别差 +0.84 [0.66, 1.04]、+1.14 [0.90, 1.41] pp）；AnEn（14.34%）相对线性锚点也不显著（差 +0.19 pp，CI −0.17~+0.55），显著落后于 `lgbm_full`（+1.41 pp，CI +1.14~+1.69）。说明 `lgbm_full` 的领先同时来自多变量物理特征组合与合适的 LightGBM 树结构超参。
3. **误差瓶颈主要在 WRF NWP 辐照输入质量，而非功率转换拟合本身**（与 Tao et al. 2024, *Applied Energy* 373:123825, `10.1016/j.apenergy.2024.123825` p.11 对 station08 的归因一致，也与 Larson 2016 的 MOS 偏差校正机制呼应）：
   - 在 105,083 白天行上，**NWP GHI 与实测 LMD GHI 的相关系数仅 0.785、RMSE 195.8 W/m²、平均偏低 −34.3 W/m²**；而非 `station09` 的 9 个站中，实测 GHI 与实测功率的相关性普遍达 **0.905–0.986**，显著高于 NWP GHI 与实测 GHI 的相关性（0.736–0.879）。LMD 在这里仅用于事后诊断 NWP 质量，从不作为模型输入。
   - 分站对照最典型的是 `station04`：NWP GHI 平均偏低 **−158.9 W/m²**、与实测 GHI 相关性仅 **0.736**、RMSE **295.2 W/m²**，直接拉低 `nwp_direct`（26.91%）、线性锚点（21.85%）和 `lgbm_full`（19.37%，各站最高误差）的精度，而该站实测 GHI 与功率相关性仍达 0.946（另叠加其 4.72% 超铭牌记录因素）。`station09` 实测 GHI 与功率相关性较低（0.798）且样本时段短，表现另论。
   - 模型层面 `lgbm_full` 已把 `bias_mw` 压到 **+0.075 MW**（远低于 `nwp_direct` 的 +0.717 MW 和 `lgbm_swdown` 的 +0.350 MW），说明**系统性 NWP 偏差已被特征学习基本校正，剩余误差主要是逐时次、非平稳的随机 NWP 辐照误差**，这决定了单靠换更复杂的回归器难以继续大幅下降。
4. **增益有明确天气与季节边界，暴露后续改进的真正靶点**（分组变量严格取测试时的外生 NWP 预报特征，不按实测误差挑组）：
   - 按 NWP 晴空指数 `cs_index`（`GHI/(1361·cosz)`）分层：在 `cs_index < 0.4`（强云遮预报，占样本 **24.8%**）下，`lgbm_full`（14.67%）与线性锚点（14.72%）之差仅 **−0.06 pp（95% CI −0.61~+0.48，不显著）**，`lgbm_phys` 也仅 14.55%，该组 NWP-LMD GHI 相关性降到 0.49；在过渡云况 `cs_index 0.4–0.75`（占 73.2%）`lgbm_full` 优势显著（差 **−1.59 pp**，CI −2.04~−1.14）；`cs_index > 0.75` 组虽差 −3.41 pp（CI −5.28~−1.44）但只占 2.0% 样本且线性锚点本身异常偏高（17.92%）。**总体 1.22 pp 的领先主要由过渡云况贡献，在强云遮场景复杂模型无显著增益**。
   - 折级胜率并不普涨：87 折中 `lgbm_full` 仅 **62 折（71.3%）**优于 `linear_sw_cosz`；劣势集中在 `2019-03`（2/9 站胜，站均差 +1.72 pp；最差 10 折中 3 月占 4 席）与 `2018-08/09`（换季初期），而在 `2018-10`（−3.58 pp）、`2019-06`（10/10 胜，−2.79 pp）大幅领先。结合 Persson et al. (2017) 观察到的季节变率漂移与 Bergmeir et al. (2018, `10.1016/j.csda.2017.11.003`) 关于非平稳外生序列随机切分会低估误差的论述，合理解释是：**GBDT 分段常数树外推弱，遇到训练期未覆盖的换季 NWP 偏差分布时容易错套历史非线性映射，线性锚点反而具线性外推韧性**。
   - 稳健性旁证：72 h 训练隔离 `embargo3_n105083` 在**同一 98,846 行子集**上 `lgbm_full` 为 12.59%（16 h）vs 12.48%（72 h），差 −0.108 pp（CI −0.211~−0.011），说明领先不靠临近测试月的短期训练样本（不同行数样本框绝不直接互比）；含历史输入的 Cross-Unet（14.13%）在 `D−1` 08:00 业务截点下也没打过纯 NWP `lgbm_full`，支持 Zhang et al. (2026, NC, `10.1038/s41467-026-73817-3`) 原文强调「历史+预报融合」时必须考虑业务截点与历史段滞后间隔。
   - **跨文献数字边界**：按 Yang et al. (2020)，`nrmse_cap_pct` 仅在同一测试框内同分母、同可预报性条件下成立，不把本表 12.93% 与其他文献站点/分辨率/气象源的数字直接比高低。AnEn 的 Table III 图片参数（`τ_δ=13.5, a1=200, a2=1, N=5, b1=0.3`）已于 2026-12-25 渲染 PDF 第 7 页（期刊 p.274）目视核对为 EDAC NAM 行一致（核对记录见 `projects/pv_pvod_day_ahead/literature/reading_notes/zhang-2019-anen.md`）。
   - **对下两阶段的输入**：SOTA 阶段检验纯 NWP 深度架构（MATNet `fw`-only）能否挑战强树（结果见 4.3 节：未能挑战成功）；改进阶段**不盲目加参**，而针对上述已证实的短板从文献选机制做受控消融——①跨季节/换季 NWP 偏差漂移与树外推弱；②强云遮（`cs_index<0.4`）场景增益缺失；③NWP 随机辐照误差主导下借物理转换关系（晴空指数化）或互补融合提升泛化；④吸取 SOTA 教训保证训练目标与白天业务评估口径一致。

### 4.3 SOTA 阶段结果与归因（2026-12-26：MATNet `fw`-only 纯 NWP 适配全量 87 折）

**实验设计（参照领域论文的受控对比与消融披露规范）**：对比设计遵循「固定切分/样本框/指标/显著性检验，只改变被考察方法，完整披露适配偏差与消融对照」的领域惯例（PTFNet 消融仅列部分基线造成的选择偏差已在笔记中批判，故本报告**无论结果好坏全部列出**）。实现直接加载官方 `arco-group/MATNet` 固定 commit `4e897186045fefbee687fb459692da985dec3918` 的 MIT `MATNet(nn.Module)` 与层类（逐字提取到本地忽略目录 `projects/pv_pvod_day_ahead/local_src/MATNet_src/model_core.py`，不依赖本环境未安装的 `pytorch_lightning`；官方 `MPVForecaster` 只是 PL 包装器，优化器 Adam `lr=1e-3`、ReduceLROnPlateau `factor=0.2, patience=20, min_lr=5e-5`、MSE 与固定 200 epochs 取最优验证 checkpoint 均由纯 torch 循环复刻）。`_fw_forward` 与官方完整 `forward(x1=0, x2=0, x3=fw)` 逐层等价，运行前自检 `branch_equiv_diff=0.0`；这也与官方 `src/miner.py` 的 `branch_ablation`（不启用支路输入置零触发 `forward` 对应单支路分支）在机制上一致。

- **适配项（与原论文差异如实声明）**：
  1. 未来天气 `fw` 由原文 33 维 OpenWeatherMap/Solcast **未来真实气象记录代理（oracle）**改为 PVOD **7 维真实 WRF NWP**（缺云量/降水/天气描述编码，辐照只有 GHI 与 DNI，且含真实 WRF 预报误差）；
  2. 任务尺度由 Ausgrid **26 户聚合、1 h 分辨率 24 步、两年连续序列、80/20 随机切分（`random_split`）**改为 PVOD **单站 15 min 96 步、月滚动 cutoff（`train_cut`）内严格时间顺序 80/20 内层验证**（训练窗口 `fit` 仅 **24–267 个日块**，中位数 **128**，比官方随机切分规模更小且尾部验证更贴近部署分布）；
  3. 训练目标沿用官方对整段 96 步（含夜间 0 功率点）求 MSE、Sigmoid 容量标幺输出，评估严格只在主协议 `cosz > cos85°` 的 **105,083 行白天框**上算 `nrmse_cap_pct`（后处理 clip `[0, cap]`）；
  4. 随机种子用项目 seed `20261222`（官方 `42`）；纯 torch 循环每轮含最后不足 batch 的尾批（官方 `DataLoader(drop_last=True)` 丢尾批）；训练滑窗 `step=96` 按行索引跳步，受源数据缺行影响有 **3.05%** 的窗口起点落在 `00:15` 而非自然日 `00:00`（窗口内 NWP 与标签同刻对应不错位，仅窗口相对位置有轻微相位差，已如实记录）。
- **运行与核验**：本机 RTX 4080 SUPER 上 87 折固定 200 epochs 正常完成，累计单折训练评估耗时 **1008.1 s（16.8 min）**、均值 **11.59 s/折**（远快于 12-24 在 3070 Ti Laptop 上按 5 epochs 外推的 0.9–1.7 h 预估）。`branch_equiv_diff=0.0`；保存 `predictions.parquet` 独立复算 `nrmse_cap_pct` 误差 <1e-10；仅 1 折有 7 个非测试目标 NWP 网格单元缺失经 `ffill`/训练均值填充。汇总脚本 `projects/pv_pvod_day_ahead/sota_eval.py`、`projects/pv_pvod_day_ahead/sota_sub.py`，整理输出在新目录 `projects/pv_pvod_day_ahead/reports/sota_synthesis/`。

| 模型（同 105,083 白天行） | 角色 | nRMSE_cap% (95% CI) | 配对差值（相对 `lgbm_full` / `linear_sw_cosz`，pp，95% CI） |
|---|---|---:|---|
| **lgbm_full** | 主表强树参照 | **12.93 (12.45–13.41)** | — |
| lgbm_phys | 主表子集树 | 13.49 (13.08–13.90) | vs full: +0.56 (+0.31~+0.81) |
| linear_sw_cosz | 主表线性锚点 | 14.15 (13.72–14.59) | vs full: +1.22 (+0.85~+1.58) |
| lgbm_swdown | 单 NWP GHI 树 | 14.59 (14.16–15.04) | vs lin_cosz 对比亦优于 MATNet（见下） |
| **matnet_fw** | 领域 SOTA 纯 NWP 适配 | **14.98 (14.53–15.42)** | vs full: **+2.05 (+1.73~+2.35)**；vs lin_cosz: **+0.82 (+0.42~+1.22)** |
| cross_unet（含历史输入） | 4.5 节单独表参照 | 14.13 (13.61–14.63) | 含 cutoff 前 24 h LMD+功率，**不与 NWP-only 混排名** |

**归因与逻辑链条（从表面失败到机制证据，再到公平同子集判断）**：

1. **表面结论：MATNet `fw`-only 不仅输给了强树，也输给了简单线性锚点与单变量树，且优势完全无月份/云况支撑**：
   - 总体 **14.98%** 比 `linear_sw_cosz`（14.15%）差 **+0.82 pp**（CI +0.42~+1.22），比仅吃 **1 个 NWP 变量（GHI）** 的 `lgbm_swdown`（14.59%）也差 **+0.39 pp**（CI +0.04~+0.72，`prob_better=0.986`）。这个反证很关键：MATNet 有 7 个 NWP 输入，信息维度远多于单 GHI 模型，却仍低于 `lgbm_swdown`——**失败不能归咎于「NWP 输入通道不够」，核心在训练样本规模与优化机制错位**。
   - 11 个目标月份的池化 nRMSE **没有任何一个月低于 `lgbm_full`**；87 折中折级 nRMSE 胜过 `lgbm_full` 的仅 **15 折（17.2%）**。在 Baseline 中 `lgbm_full` 尚能与线性持平的强云遮组（`cs_index<0.4`），MATNet 为 **16.03%**（显著差于线性 +1.31 pp，CI +0.43~+2.15）；在换季 `2019-03` 偏差达 **−1.20 MW**（低估），表现比换季劣势的 `lgbm_full` 更脆弱。
2. **机制取证：训练损失口径错位触发「全 0 吸引子」塌缩，放大了失败**：
   - 预算与收敛层面：`best_epoch` 中位数仅 **32**（均值 53.0），**26/87 折（30%）在 <20 epochs 就到验证最优**，随后 100 多轮验证损失上升（小样本严重过拟合）；`n_fit_windows` 与 `best_epoch` 正相关（r=0.33，训练窗口越少越早过拟合）。
   - 塌缩层面：有 **6 折**测试预测容量标幺标准差 **< 0.01**（最小 `1.8e-10`，预测完全恒常），按 `best_epoch <= 2` 计则有 **8 折**，**全部集中在 `station09`**（全部 8 折都在第 1–2 epoch 后验证损失恒定不变、200 轮空转后被迫选回 epoch 1–2 权重）。结果 `station09` 的 `matnet_fw` **nRMSE 高达 19.72%**（`lgbm_full` 在该站仅 **6.55%**、线性锚点仅 **6.27%**），该站 **68.2% 白天行预测为 0**、平均预测标幺仅 0.0017（真实均值 0.1565）。
   - 单折过程诊断（`station09_2018-11`，cutoff 前数据实测）揭示了因果机制：训练目标是**含夜间 0 的全 96 步 MSE**，该折 `fit_y` 全天均值标幺仅 **0.0638**（夜间全 0、白天峰值有限），导致「预测全 0」天然就是极低的 MSE 吸引子（全 0 的 MSE≈真值平方均值）；初始模型输出偏高（ep1 预测上限 0.576）使梯度猛地把输出往 0 压，`lr=1e-3` 步长下 `ep2` 预测上限即从 0.576 掉到 0.086，`ep4` 掉到 0.0042，`ep5` 到 0.0003——输出在 **Sigmoid 负饱和区梯度消失**、网络固定在恒 0 附近。而业务评估只看白天行，**训练 MSE 奖励夜间归零与压平低出力、测试却只考白天**，两者错位是塌缩的直接温床。其他站因白天均值标幺更高（如 `station00` 对应折 `fit_y` 均值 0.139）未陷入该陷阱，但普遍过拟合。
3. **公平同子集检验（严格遵守报告 5.1 节同子集对比原则，不用不同行数直接比）**：训练塌缩固然是失败放大器，但必须回答「剔除塌缩后 MATNet 本身是否其实能打」。在固定剔除规则下的共同子集上重算全部模型与配对 bootstrap（2000 次、seed 20261222）：
   - 剔除 6 个预测标幺 std < 0.01 的塌缩折后（**同一 81 折 / 98,178 行**）：`matnet_fw` **14.43%**、`linear_sw_cosz` **14.53%**、`lgbm_full` **13.25%**、`lgbm_phys` 13.84%。MATNet 相对线性锚点差 **−0.11 pp（95% CI −0.54~+0.29，跨 0 不显著，属无显著差异）**，但相对 `lgbm_full` 仍显著落后 **+1.18 pp（CI +0.86~+1.47）**。
   - 更宽口径剔除全部 8 个 `best_epoch <= 2` 折（恰等于去掉 `station09` 全站，**同一 79 折 / 96,023 行**）：`matnet_fw` **14.45%** vs `linear_sw_cosz` **14.68%**（差 −0.23 pp，CI −0.67~+0.18 仍无显著差异）vs `lgbm_full` **13.38%**（MATNet 仍差 +1.07 pp，CI +0.76~+1.38）。
   - **结论稳健**：即使完全排除塌缩事故，纯 NWP `fw`-only MATNet 的拟合能力也只相当于一个 2 特征线性模型，距 14 特征强树仍有约 1.1–1.2 pp 的显著差距。
4. **文献对照与对改进阶段的结论性输入**：
   - 本结果**印证了文献阅读笔记（`projects/pv_pvod_day_ahead/literature/reading_notes/tortora-2026-matnet.md`）事前列出的四点不可比预警**：原文在 Hebei（PVOD `station00`）报的 RMSE 0.0763 来自**完美未来气象代理（零 NWP 误差）+ 1 h 分辨率含夜间零功率 + 跨站 zero-shot**，放到真实 WRF NWP + 严格业务 cutoff + 白天掩码 + 单站小样本从头训练下完全不成立。MATNet 原文自身也声明 33 维 `fw` 用实测记录替代存档预报是「controlled experimental proxy」（Tortora et al. 2026, *Front. Artif. Intell.*, `10.3389/frai.2026.1891798`），本实验正是把它的未来支路还原成真实预报后的结果。
   - 与 Cross-Unet（含历史输入适配版 14.13%，显著差于 `lgbm_full` +1.19 pp，见 4.5 节）放在一起看，**两类深度架构在真实 WRF NWP + 业务截点约束下都没能击败 `lgbm_full`**。这与 Baseline 4.2 的判断形成闭环：当前误差由 NWP 输入质量与季节/天气分布漂移主导，**加大模型深度或引入有限历史上下文没有红利**。
   - **改进阶段的双线任务由此明确**：
     - **主线（提升主协议精度）**：在最强合法基线 `lgbm_full` 之上做轻量机制改进与逐项消融（不碰 7 主模型表、不改 105,083 框），直接针对换季偏差漂移（文献：CDG 的 NWP 季节漂移校正与迁移微调、Zhang 2015 的近窗线性去偏差、Larson 2016 的 MOS）、季节包络解耦（Persson 2017 的晴空归一化建模 `GBRT n` 与 Yang 2020 的晴空指数操作域）、以及强树与线性锚点的互补（AnEn 2019 的分箱 Blending 思想 + Bergmeir 2018 的时间顺序内层验证要求）。
     - **机理闭环验证线（检验 SOTA 根因推断是否成立）**：针对刚才定位的「训练含夜间 MSE 导致低出力序列陷入全 0 吸引子」这一具体假设，在 `station09` 及对照折上做受控消融——保持模型结构、超参、样本窗口、随机种子与 200 epochs 预算完全不变，**只把训练 MSE 改为白天槽位（`cosz > cos85°`）掩码加权 MSE**，检验是否消除塌缩并改善评估指标。若能复现预期方向，SOTA 失败归因就不只是事后解释，而得到了因果干预实验的直接证明（优秀论文 failure analysis 的标准做法）。

### 4.4 通用方法对照（仅 `method_control`，不是领域基线，105,083 新框）

结果在 `projects/pv_pvod_day_ahead/reports/method_controls_105083/`（独立复算差 0.0，超参沿用对照脚本）：
- RandomForest（3 seeds 预测均值）：**13.77%**（CI 13.31–14.27）；
- XGBoost（3 seeds 预测均值）：**14.07%**（CI 13.54–14.62）；
- OLS14（与 `lgbm_full` 同 14 特征线性回归）：**17.73%**（CI 16.39–19.00）。

未在新框架重新运行、仅作历史或事后探索的项：DLinear 适配（旧 n=104,467 下 16.74%）、`p48` 与训练天数 gate（事后探索，不入主表）。撤回目录 `reports/main/`（0 h 泄漏缓冲）与 `reports/sensitivity/` 禁止引用，其旧汇总文件已从 Git 跟踪移出（本地保留），备查说明统一收录于 [../../ARCHIVE_cn.md](../../ARCHIVE_cn.md)。

### 4.5 我方自建的深度模型业务窗口适配对照（不与 NWP-only 主表混排名）

- **Cross-Unet 业务窗口适配版**（在统一业务 cutoff 下，额外输入 cutoff 前 24 h 历史 LMD+功率与目标日 NWP；模型类参数、100 epochs / patience 10 / batch 128 训练上限沿用，但采用固定 lr=1e-4、月滚动切分、业务窗口起点差 40 h，属适配版而非官方复现）：**14.13%（95% CI 13.61–14.63）**，87 折 / 105,083 行（独立复算差 0.0）。比 `lgbm_full` 高 **+1.19 pp**（配对 CI 0.85–1.53，显著更差），与 `linear_sw_cosz`（14.15%）基本持平（差 −0.03 pp，CI −0.46–0.41）。结果：`reports/cross_unet_business_day_ahead/`。

### 4.6 改进阶段：受控消融、负结果边界与物理-上下文特征增强（2026-12-26）

**方法论与实验细节设计依据（参考优秀领域论文的对比实验设计）**：改进实验不临时在测试集上挑方案，统一遵守「预先声明全部受试变体并全部公布（含负结果与 CI 跨 0 项），主协议 87 折 / 105,083 白天框 / `train_cut` / 2000 次日块配对 bootstrap（seed 20261222）与统一 `[0, cap]` 后处理不变，自研改进变体不冒充文献原模型也不改动 7 主模型主表」的规则。具体实验细节设计参考以下已读全文的文献惯例：
- **模块与输入消融范式**：Tao et al. 2024（PTFNet，*Applied Energy* 373:123825，`10.1016/j.apenergy.2024.123825`）的 **`Original`（14 特征）vs `Augmented`（+6 个物理/几何衍生特征）** 受控对比与组件消融（同时吸取其正文只列 7/10 基线的选择偏差教训，本报告**全量列出所有受试变体**）；Ouyang et al. 2025（MSTFCN，*Energy Informatics*，`10.1186/s42162-025-00531-7`）的 `Original` vs `Augmented` 消融与**多随机初始化重复验证**（原文 10 次取均值，本阶段预算内取 3 个固定 seeds `20261222/23/24` 且**每个 seed 同步重训基线做同 seed 配对**）；Liu et al. 2025（CDG，`10.1016/j.enbuild.2024.115212`）的分项机制拆解与 5 次独立重复思想。
- **因果根因干预（failure analysis + fix validation）**：把 SOTA 的因果假设拆成「只改训练损失」与「训练+选模损失同时改」两组变体，控制结构/超参/种子/窗口数组严格逐位不变（`window_construction_identical_to_baseline: true` 断言通过、`branch_equiv_diff=0.0`），证明效应来自哪一环，而非事后解释。
- 改进变体角色一律记为 `improvement_ablation_candidate`（自研机制组合），**不写入 `method_register.csv` 领域基线名额，不改动第 3 节主表 7 模型与 12.93% 主结果**；若未来晋升主模型须用户另行确认并改协议配置。

#### 4.6.1 第一轮 A：MOS 校正、晴空目标与自适应融合的 2×2 + 融合消融（负结果边界）

**假设与设计**（脚本 `projects/pv_pvod_day_ahead/imp_run.py`，配置在 `config.yaml` 的 `improve` 段，全部固定参数零测试调参）：
- `imp_mos`：文献灵感来自 Zhang 2015 的紧邻短历史线性去偏差、Larson 2016 的 OLS MOS 后处理与 CDG 2025 的 NWP 季节偏差漂移观察。实现上严格用 cutoff 前**内层时间 80/20 切分的样本外预测**（内层前 80% 天训练 LGBM 预测后 20% 天）计算按 NWP GHI 三分箱的收缩残差均值（伪计数 50、上限 ±5% 容量防异常）来校正 `lgbm_full` 测试预测；分箱阈值只来自内层验证段 NWP，残差只用内层样本外真值，零泄漏。
- `imp_cs`：文献灵感来自 Persson 2017 的晴空归一化建模（`GBRT 1n/2n`）与 Yang 2020 的晴空指数操作域，晴空包络用 Haurwitz (1945) 公式 `GHI_cs = 1098·cosz·exp(−0.057/cosz)`（公式与常数经 `pvlib.clearsky.haurwitz` 官方文档核实；Haurwitz, B., *Journal of Meteorology* 2:154–166, 1945），训练目标改为 `y / p_env`（`p_env` 按 1000 W/m² 对 1 标幺容量映射），预测还原后统一 clip `[0, cap]`。
- `imp_cs_mos`：两者组合（与基线、`imp_mos`、`imp_cs` 构成完整 2×2 因子设计）。
- `imp_blend`：文献灵感来自 AnEn 2019 的 Blending 与 Bergmeir 2018 的时间顺序验证要求。在 cutoff 前内层验证 B 段用固定权重网格 `{0, 0.05, ..., 1}` 选使 B 段容量 nRMSE 最小的凸组合权重 `w`，再作用于主表 `lgbm_full` 与 `linear_sw_cosz` 的测试预测（测试预测直接复用主表预测列，逐位一致）。

| 变体（同 87 折 / 105,083 行，主 seed 20261222） | nRMSE_cap% | 相对 `lgbm_full` 配对差 pp（95% CI） | 结论 |
|---|---:|---:|---|
| `lgbm_full`（基线） | 12.9312 (12.45–13.41) | — | 最强基线 |
| `imp_mos`（+MOS 残差校正） | 13.3372 | **+0.406 (+0.306 ~ +0.507)** | **显著变差**（`prob_better=0`） |
| `imp_cs`（晴空包络目标） | 12.9101 | −0.023（−0.184 ~ +0.136） | 点值微好但**不显著**（`prob_better=0.62`） |
| `imp_cs_mos`（组合） | 13.4572 | **+0.524 (+0.342 ~ +0.699)** | **显著变差** |
| `imp_blend`（内层验证凸组合） | 13.0274 | +0.097（−0.037 ~ +0.229） | 略差且**不显著**（`prob_better=0.076`） |

- **因子交互与 3 seeds 稳定性（同 seed 重训基线配对）**：MOS 主效应在无晴空目标时为 **+0.406 pp**、有晴空目标时为 **+0.547 pp**，交互项 **+0.141 pp（95% CI +0.085~+0.198）** 显著为正——两模块不仅不互补反而相互放大方差。3 个 seeds 同配对检验完全一致：`imp_mos` 差值 **+0.406 / +0.386 / +0.414**（CI 全 >0，稳定显著变差）；`imp_cs` 差值 **−0.023 / −0.049 / −0.035**（CI 全跨 0，方向微好但不显著，折胜率 42/87 接近随机）；`imp_blend` 差值 **+0.097 / +0.079 / +0.091**（CI 全跨 0）。内层选权重有明显迁移失效：内层验证段有 **79.3%** 的折选出 `w_lgb < 1`（认为掺入线性更好，`w_lgb` 均值 0.66），但到测试月整体并没有变好。
- **为什么文献里有效的 MOS / Blending 在这里不灵（逻辑解释）**：
  1. Zhang 2015 用 3 天线性校正的对象是**带明显系统偏差的未校准物理链**（其 DA nMBE 约 −2.3%~−4.1%）；AnEn 2019 的 Blending 混合的是 **NAM/GFS/SREF 三个独立 NWP 源**各自的预测（误差来源不同、存在空间/模式互补）。而本项目的 `lgbm_full` 已通过 14 特征非线性学习把总体 `bias_mw` 压到 **+0.075 MW**；`imp_mos` 虽进一步把 bias 推到 −0.002 MW，**nRMSE 却显著上升 +0.41 pp**——证明它消掉的微小均值偏差远抵不上「把内层抽样残差噪声加进测试预测」引入的额外方差。剩余误差主体是 NWP **逐时次随机误差**而非固定均值偏差，后处理去均值偏差无解。
  2. `blend` 的两个组分高度同源（都吃同一套 NWP GHI，误差强相关），缺少 AnEn 原文多 NWP 源的独立性；且内层验证段是训练期尾部 20% 天数，与目标月之间存在季节漂移（呼应 Bergmeir 2018 对非平稳序列内层验证外推的告诫与 Persson 2017 的验证-测试季节漂移实证），在内层验证学到的混合权重搬到目标月失效。
  - 结果目录（全部新建未覆盖旧结果）：`reports/improve_ablation_business_day_ahead/`、`reports/improve_ablation_seed_20261223/`、`reports/improve_ablation_seed_20261224/`，汇总在 `reports/improve_synthesis/`（脚本 `imp_deep.py`）。

#### 4.6.2 SOTA 机理因果干预：白天掩码 MSE 两组变体全量实验（证实塌缩根因，也暴露欠样本抖动本质）

**干预设计**：用 `projects/pv_pvod_day_ahead/mat_dayloss.py` 运行两组变体的全量 87 折（各写全新目录 `reports/matnet_train_only_business_day_ahead/` 与 `reports/matnet_train_and_val_business_day_ahead/`），与 4.3 节原版 `matnet_orig` 严格同一模型类、超参、batch=16、200 epochs、seed 20261222、学习率调度与 80/20 内层窗口（脚本启动时断言 `fit_x/fit_y/val_x/val_y` 与原版 `np.array_equal` 完全相等才运行）：
- 变体 1 `train_only`：训练 loss 改为只在窗口内 `cosz > cos(85°)` 白天槽位求加权平均 MSE（`sum(mask·err²)/sum(mask)`），**选模验证 loss 仍用原版全 96 步 MSE**——分离纯训练损失的作用。
- 变体 2 `train_and_val`：训练 loss 与内层验证选模 loss **同时**改为白天槽位 MSE（口径与主协议白天业务评估对齐）。
- 三个变体在**完全相同的 105,083 白天行**上直接配对 bootstrap（无需子集剔除）。跨变体对比脚本 `projects/pv_pvod_day_ahead/dayloss_eval.py`，结果在 `reports/dayloss_synthesis/`。
- **补充变体 3 `mat_minmax`（目标 min-max 缩放，保留全 96 步 MSE）**：2026-12-25 在另一台 RTX 3070 Ti Laptop 上先行完成，现以独立脚本 `projects/pv_pvod_day_ahead/mat_minmax.py` 归档（不改动 `matnet_baseline.py` 原版代码）。它**不去掉夜间锚点**，只把训练目标从 `y/cap_mw`（容量标幺 Sigmoid）改为**截点前实测功率 min-max 缩放**（预测反变换回 MW 后同样 clip `[0, cap]`），输入 NWP 窗口与原版逐元素相等（脚本启动断言）。结果独立存放于 `reports/matnet_minmax_target_business_day_ahead/`。

| MATNet 变体（同 105,083 白天行） | nRMSE_cap% (95% CI) | 相对 `matnet_orig` 配对差 pp（95% CI） | 塌缩折数（pred 标幺 std<0.01） | `station09` nRMSE | `station09` 平均预测标幺（真值 0.1565） |
|---|---:|---|---:|---:|---:|
| `matnet_orig`（全 96 步 MSE） | 14.98 (14.53–15.42) | — | 6 | 19.72% | 0.0017 |
| 变体 1 `train_only`（仅训练白天掩码） | 15.69 (15.23–16.14) | **+0.71 (+0.45 ~ +0.96)**（显著变差） | **0** | **13.48%** | 0.1692 |
| 变体 2 `train_and_val`（训练+选模白天掩码） | 14.99 (14.54–15.45) | +0.01（−0.24 ~ +0.25）（无显著差异） | **0** | **13.20%** | 0.1668 |
| 补充变体 3 `mat_minmax`（目标 min-max，全槽 MSE） | 14.27 (13.78–14.77) | 点值 −0.71（跨机未算配对 CI） | **0** | **7.10%** | 0.1303 |

**因果结论（三层分离，既有证实也有证伪）**：
1. **证实（训练侧根因）**：4.3 节提出的「含夜间 MSE 导致低出力序列陷入全 0 吸引子」假说被因果干预**直接证实**——只改训练 MSE 的掩码（不动选模指标）就使塌缩折数从 **6 降到 0**，`station09` 平均预测从 0.0017 恢复到 0.169（夜间零值不再奖励全 0 输出，模型重新学习白天曲线，该站白天内层验证最优 MSE 降至约 0.0011–0.019 并正常选到 `best_ep` 16–67 而不再停在 1–2）。
2. **证伪（整体精度假设）**：消除塌缩**并没有换来总体精度提升**。`train_and_val` 总体 14.99% 与原版 14.98% 完全无显著差异；`train_only` 更显著恶化到 15.69%（训练要求白天非零、选模却仍惩罚夜间非零，出现「目标撕裂」，选出的 checkpoint 在两套标准之间妥协失真——所以**训练目标与选模标准必须对齐一致**这一一般原则在此得到印证）。分站看，`station09` 改善的约 6.2–6.5 pp 被 `station03`（13.60%→19.98%）、`station05`（12.84%→17.98%）、`station06`（9.49%→10.78%）等站的明显恶化抵消掉了。
3. **波形取证揭示深层瓶颈（为什么去掉夜间后别的站又变坏）**：这些变差的站预测均值与总标准差看似正常（如 `station03` 预测均值 0.40 / 标准差 0.25 对真值 0.375 / 0.26），但**日内相邻 15 min 预测差分标准差暴涨**——`station03` 的 `matnet_dayval` 差分 std 达 **0.104**，是真实曲线（0.074）的 **1.4 倍**、`lgbm_full`（0.036）的 **2.8 倍**（`station09` 干预后预测差分 std 0.071 也是真实 0.034 的 2.1 倍）；其代价是相关系数下降（`station03` corr 从 0.868 降到 0.704）。原因在于官方 `_fw_forward` 只取序列**最后一个 token 的隐向量**经 `fc2`（`Linear(d_model, 96)`）直接吐出 96 个独立标量，槽位之间缺乏局部卷积/序列平滑约束：含夜间 MSE 时大量零目标起了「零点锚定」压制高频噪声（代价是低出力站塌缩），去掉夜间锚定后在每折仅 24–267 个训练日块的小样本下，各槽位独立权重分别拟合训练噪声，产生**逐槽位过拟合的高频锯齿（超离散 overdispersion）**。
   - 与之对照，**`lgbm_full` 则处于相反的「欠离散」（underdispersion）状态**：`lgbm_full` 在 `station03/05/09` 的日内差分 std 仅为真实曲线的 **0.49 / 0.39 / 0.44 倍**（曲线明显比真实平滑），这与 Mayer & Gróf (2021) 指出的均值型预测模型方差低估（underdispersion）现象一致。
   - **文献与理论归纳**：这印证了 Dolara et al. (2015, `10.1016/j.solener.2015.06.017`) 与 Mayer & Gróf (2021, `10.1016/j.apenergy.2020.116239`) 的共同判断——**模型结构复杂度本身不是精度瓶颈，训练/标定数据量与输入信息才是**；在 663 万激活参数（完整模型实例 2,006 万参数）对 24–267 个训练日块的极端参数-样本比下，单改损失掩码无法突破深度网络的样本量极限（Bergmeir 2018 的小样本过拟合与非平稳验证逻辑同样适用）。
4. **补充旁证（目标缩放变体，跨机非同批配对）**：`mat_minmax` 表明无需去掉夜间锚点，仅把目标改为截点前功率 min-max 缩放即可消除全部塌缩折（最小折标幺 std 由 `1.8e-10` 升至 **0.0524**），并把 `station09` 从 19.72% 修复到 **7.10%**（接近 `lgbm_full` 在该站的 6.55%），总体降至 **14.27%**（与 `lgbm_full` 差 **+1.34 pp [95% CI +1.05~+1.62]** 仍显著差；与 `linear_sw_cosz` 差 **+0.12 pp [−0.29~+0.51]** 无显著差异）。机制与 4.3 节「全 0 吸引子」解释相容：min-max 按本站截点前功率极差拉伸了低出力站的目标动态范围，减轻了 Sigmoid 负饱和区梯度消失。注意该变体在 3070 Ti Laptop（2026-12-25）上训练，与 4.3/4.6.2 的 4080 SUPER（2026-12-26）硬件不同，本机暂无 `matnet_orig` 逐样本 parquet，故只报点值差 −0.71 pp、**不宣称相对原版的配对显著性**；其角色为 `target_scaling_ablation_not_primary`，不进主表也不替代 4.3 节原版 SOTA 锚点。

#### 4.6.3 第二轮（主线正向改进）：物理分解/转置 + 业务合法 NWP 上下文特征增强

**承上启下的逻辑推理**：前两轮分别排除了「后处理纠偏」（MOS 显著有害）和「大深度模型单改损失掩码」（抖动且欠样本）两条路。但回看 Baseline 已证实的两个事实——(i) `lgbm_full` 相比只用 GHI+cosz 的 `lgbm_phys` 仍显著好 **0.56 pp**（多维输入信息红利仍在）；(ii) 深度序列模型唯一比逐行独立 LGBM 多使用的合法信息是**目标日 NWP 序列的相邻时效上下文**（`PTFNet/MSTFCN/CDG` 都用序列输入，而逐行 `lgbm_full` 只读单点 NWP）——就提出了一个干净可证伪的假设：**把组件倾斜面物理量与业务时点已可知的同一 WRF 预报文件内的邻时 NWP 信息显式做成物理/上下文特征，交给超参与训练流程完全不变、低方差抗过拟合的 LGBM，能否在不动模型复杂度的前提下拿到信息增益？**

**实验设计与输入特征（完全对齐 PTFNet `Original vs Augmented` 与 2×2 因子范式）**：
- 模型与训练零改动：所有特征集都用同一个 `pvc._fit_lgb`（主表 `lgbm` 段超参、`0.8` 时间顺序内层早停、再全量重训）与同一 `train_cut`。脚本内置自检：在 seed 20261222 下基准特征集 `f_base` 生成的预测与主表 `lgbm_full` 最大绝对差为 **0.000e+00 MW**，证明唯一变量就是特征列。
- 2×2 因子特征组（`phys` 6 列与 `ctx` 5 列均写死在 `config.yaml` 的 `improve_feat` 段）：
  - **基线 `f_base`**（14 列）：主表 `FULL_FEATS`（7 NWP + 5 时间几何 + `cs_index` + `temp_cell`）。
  - **物理模块 `phys`（+6 列 = 20 特征，列数恰与 PTFNet 增强版相同）**：`nwp_dhi`（闭合散射 `max(GHI − DNI·cosz, 0)`，AnEn 2019 三辐照输入依据）、`nwp_diffuse_frac`（`DHI/max(GHI,10)`）、`nwp_beam_ratio`（`DNI/max(GHI,10)`）、`nwp_poa`（倾斜面辐照 POA）、`poa_cell_temp`（基于 POA 的 NOCT 电池温度）、`cos_aoi`（组件入射角余弦）。POA/倾角/`cos_aoi` 严格复用本仓库已核验的 `physical_chain.py` 几何与公式（解析 `metadata.csv` 的 `Array_Tilt`、南向 180°、Liu-Jordan 天空项 + 地面反照率 0.2 + 直射项、NOCT=45°C 从 `config.yaml` 既有 `physical_chain` 段显式读取），依据 Mayer & Gróf (2021)「分离与转置对链间误差贡献最大」和 PTFNet 的物理中间量增强实证。
  - **NWP 上下文模块 `ctx`（+5 列 = 19 特征）**：在完整 15 min 时间网格上**只对 NWP 预报列**计算 `ghi_roll3_mean`（`t±15 min` 三点均值）、`ghi_roll7_mean`（`t±45 min` 七点均值）、`ghi_grad_2slot`（`(GHI_{t+15m} − GHI_{t−15m})/2`，预报辐照变化斜率）、`poa_roll7_mean`（POA 七点均值）、`kt_roll7_mean`（`ghi_roll7_mean/(1361·cosz)`）。
    - **业务合法性说明**：这些上下文全部来自目标日 `D` 的 WRF NWP 预报序列本身（`D−2` 12 UTC 起报、`D−1` 02:00 到数、`D−1` 08:00–09:00 业务使用时覆盖 `D` 全天 28–51.75 h lead 窗口），**不需要任何未来实测功率、未来 LMD 或再分析场**，因此在 `D−1` 08:00 发布日前计划时完全已知、合法；缺测时隙邻近点保留 NaN 交 LightGBM 原生缺失值处理，**测试行严格固定为主协议 105,083 行，不增加任何样本过滤**。
- 组合与对照：`f_ctx`（14+5）、`f_phys_ctx`（14+6+5=25 特征，全组合）。在 3 个固定 seeds（`20261222, 20261223, 20261224`）上各自重训全部特征集做**同 seed 配对 bootstrap**，另给出与 RF/XGB 方法对照口径一致的「3 seeds 预测均值」参考列。

| 特征组（主 seed 20261222，87 折 / 105,083 行） | 特征数 | nRMSE_cap% (95% CI) | 相对 `f_base`（=`lgbm_full`）配对差 pp（95% CI） | `prob_better` |
|---|---:|---:|---|---:|
| `f_base`（= 主表 `lgbm_full`） | 14 | **12.9312 (12.45–13.41)** | — | — |
| `f_phys`（+物理分解/转置） | 20 | **12.7820 (12.32–13.23)** | **−0.150（−0.233 ~ −0.061）** | **1.000** |
| `f_ctx`（+NWP 日内上下文） | 19 | **12.8215 (12.35–13.29)** | **−0.110（−0.156 ~ −0.063）** | **1.000** |
| **`f_phys_ctx`（物理+上下文全组合）** | **25** | **12.7471 (12.29–13.20)** | **−0.185（−0.264 ~ −0.106）** | **1.000** |

**跨种子与集成稳健性（全部同 seed 配对，不作跨种子硬减）**：

| 对比（每个 seed 独立配对 bootstrap） | seed 20261222 差值 pp (95% CI) | seed 20261223 差值 pp (95% CI) | seed 20261224 差值 pp (95% CI) |
|---|---|---|---|
| `f_phys − f_base(同seed)` | −0.150 (−0.233~−0.061) | −0.202 (−0.304~−0.105) | −0.141 (−0.215~−0.063) |
| `f_ctx − f_base(同seed)` | −0.110 (−0.156~−0.063) | −0.171 (−0.229~−0.114) | −0.134 (−0.191~−0.081) |
| **`f_phys_ctx − f_base(同seed)`** | **−0.185 (−0.264~−0.106)** | **−0.304 (−0.398~−0.214)** | **−0.224 (−0.302~−0.147)** |

- 三个 seeds 下同 seed 基线 `f_base` 自身 nRMSE 分别为 12.9312 / 12.9600 / 12.9231%，而 `f_phys_ctx` 分别为 **12.7471 / 12.6576 / 12.6992%**——**全部 3 个种子、`f_phys/f_ctx/f_phys_ctx` 共 9 组配对差 95% CI 上界全部严格小于 0**（`prob_better` 均 ≥0.9995）。
- 若采用项目通用方法对照（RF/XGB）使用的「3 seeds 预测均值」形式：基线均值预测 `mean_f_base` 为 **12.907%（12.43–13.38）**，`mean_f_phys_ctx` 为 **12.675%（12.22–13.12）**；相对 `mean_f_base` 配对改善 **−0.233 pp（CI −0.311 ~ −0.156）**，相对固定主表 `lgbm_full`（12.931%）改善 **−0.258 pp（CI −0.336 ~ −0.178）**。本报告明确把**单种子口径 `12.75%`** 作为主对照值，3 seeds 均值 `12.67%` 仅作额外平滑稳健性参考，两种口径不混写。

**分层表现与「解决了什么、没解决什么」（同样用外生 NWP `cs_index` 分组）**：
- **站点层面无显著副作用、多数显著改善**：主 seed 下 `f_phys_ctx` 在 **10 个站的 nRMSE 点值全部低于 `lgbm_full`**（改善 −0.004 ~ −0.462 pp），其中 **5 个站的配对 95% CI 显著小于 0**——`station06` −0.462（−0.684~−0.242）、`station00` −0.395（−0.589~−0.212）、`station03` −0.365（−0.524~−0.205）、`station04` −0.240（−0.463~−0.033）、`station02` −0.170（−0.341~−0.003）；其余 5 站 CI 跨 0（`station01/05/07/08/09`），**没有任何一个站显著变差**。87 折中折级 nRMSE 优于 `lgbm_full` 的有 **60 折（69.0%）**（优于线性锚点的有 63 折，72.4%）。
- **缩小了「强云遮场景增益缺失」短板**：在 4.2 节 `lgbm_full` 对线性无显著优势的强云遮组（`cs_index < 0.4`），`f_phys_ctx` 达 **14.52%**，相对 `lgbm_full`（14.67%）配对改善 **−0.151 pp（95% CI −0.310 ~ −0.002，显著）**；其中单 `f_ctx` 在该组为 14.53%，说明**邻域 NWP 云团上下文在强云遮条件下补上了单点逐行特征看不到的云团平滑/边界信息**。过渡云况组改善 −0.187 pp（CI −0.275~−0.107）。
- **未根除换季外推边界（如实记录）**：`2019-03` 池化月 nRMSE `f_phys_ctx` 为 **12.54%**（优于 `lgbm_full` 的 12.71%，但仍明显高于线性锚点的 **11.18%**）；`2019-01` 池化点值（10.00%）也略高于 `lgbm_full`（9.63%）。即特征增强带来了普遍而稳健的误差下降，但**跨季节 NWP 系统偏差漂移（Liu et al. 2025 CDG 指出的核心问题）导致树模型在个别换季月份不如线性锚点**这一结构性问题仍未解决，留作后续独立课题（如训练折内显式的季节/域加权微调机制），不在本轮继续加试刷分。
- **迭代收敛纪律与未晋升声明**：第一轮负结果促使改向输入信息端设计第二轮，第二轮即取得跨种子一致显著的正结果，因此**在第 2 轮验证成立后主动收敛停止（远低于 10 轮上限），不在测试集上继续试探更多特征变体以防多重比较过拟合**。主表第 3 节仍保留 `lgbm_full`（12.93%）为当前正式主结果；`f_phys_ctx` 作为已验证的**改进候选特征集**记录在本节，是否正式晋升替代主模型由用户确认后另立版本与核对。
- **可追溯脚本与结果目录**：
  - 第 2 轮脚本：`projects/pv_pvod_day_ahead/imp_feat.py`（主运行）、`projects/pv_pvod_day_ahead/feat_deep.py`（多 seed 均值与分层 bootstrap）；
  - 第 2 轮结果目录：`projects/pv_pvod_day_ahead/reports/improve_feat_ablation/`（各 seed 的总体指标、bootstrap 与小汇总表；逐样本 `predictions.parquet` 只留本地），多 seed 均值与分层 bootstrap 汇总表在 `projects/pv_pvod_day_ahead/reports/improve_feat_summary/`。

## 5. 训练隔离敏感性与提前量分析（新 105,083 框架下已完成）

### 5.1 72 h 训练 embargo 敏感性（2026-12-24 完成）

- **为什么行数是 98,846 而不是 105,083**：72 h embargo 把训练截止推到月首 −72 h，使最早期 **2018-08 的 4 个站折**训练天数低于 `min_train_days` 参数门槛（`config.yaml` 中为 30 天；72 h 协议实际成折最小训练天数为 33 天），不满足成折条件，因此为 **83 折、98,846 行**（286 目标日口径随此折集合）。该 98,846 行 **100% 属于主协议 105,083 行**（零外部样本混入），与旧框 `embargo3`（83 折 / 98,263 行）相比多出的 583 行正是去掉 `persist` 过滤新增的合法白天样本。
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
- 目录：`projects/pv_pvod_day_ahead/reports/embargo3_n105083/`（tag 中 `n105083` 指由 105,083 规则筛出，实际行数 98,846）；同子集点值与配对 bootstrap CI 汇总（点值已从两份预测 parquet 独立复算一致）见入库文件 `projects/pv_pvod_day_ahead/reports/embargo3_n105083/same_subset_comparison.json`。

### 5.2 提前量（lead）分析

- 已对 `business_day_ahead` 与 `embargo3_n105083` 重新运行 `pvod_lead.py`（现位于 `projects/pv_pvod_day_ahead/`），正常完成；输出在 `projects/pv_pvod_day_ahead/reports/lead_analysis/`（含两个 tag 的 lead 分布、lead 分组指标、配对 bootstrap 对比与子集敏感性表）。

## 6. 作者案例复核（2021 PVOD 原论文 toy example）

- 官方示例可原样复现：原始 271,968 条、`qc=True` 36,072 条、PV_CLR 峰 16.118 MW、Kpv 最大 1.028，K 中位数等与 notebook 一致（本地兼容补丁后）。
- 审计发现官方 demo 存在日期年份写错、McClear 切片错一天、倾角被 `orientation_strategy` 覆盖、温度风速未传入、`Wh/m²` 当成 `W/m²` 并乘不可追溯常数 135、QC 阈值列误用等问题。修正后定性排序仍在，但「晴天 K≈1」依赖常数 135；原文自称 “a toy example”，**不是预测基准**。
- 详见 `projects/pv_pvod_day_ahead/author_case/README.md`；McClear CSV 与第三方源码只留本地、不入 Git。

## 7. 限制与下一步主线方向

**当前限制**
1. 数据仅约一年、10 站覆盖不齐，无检修/限电/覆雪记录，尚无外部年份或独立数据集验证；
2. 主协议是 NWP-only 可预报性评估，不是完整业务考核系统；主协议正式主结果 `lgbm_full`（12.93%）及改进候选 `f_phys_ctx`（12.75% 单种子 / 12.67% 三种子均值）目前都在同一 PVOD 单年测试框内验证，跨年份与跨数据集稳定性待独立检验；改进候选在换季 `2019-03` 等个别月份仍逊于线性锚点（见 4.6.3）；
3. NWP lead 由公开说明窗口还原，非官方逐行 issue 时间戳；
4. 主指标分母是铭牌容量而非开机/考核容量；DLinear、`p48`、训练天数 gate 等仍是旧框或事后探索，不与 105,083 主表混比；按 Yang et al. (2020)，`nrmse_cap_pct` 只在本框内排序有效，不跨文献/数据集直接比数字大小；
5. 部分文献适配口径边界仍需留痕：AnEn 固定 Table III 参数已完成图片目视核对（2026-12-25），但仍属单站 EDAC 固定参数适配（4.1 节）；MATNet `fw`-only 属官方 `branch_ablation` 思想在 PVOD 字段/分辨率/时间切分下的深度适配，不能代表 MATNet 原论文在完美代理下的性能上界（4.3 节）。

**下一步主线（已收敛为单数据集三阶段流水线，2026-12-26 确认）**
1. 实验范围固定：**现阶段只在 PVOD v5（10 站、约一年）上做预测实验**；其余外部公开数据集已完成数据准备与画像备查（见第 9 节），不在本阶段做外部数据集对比实验。跨数据集泛化留待后续以独立 `projects/<case_name>/` 与独立协议单独验证。
2. 路线 **baseline → SOTA → 改进** 三阶段依次执行并收敛完毕：
   - **baseline（已完成，见 4.1、4.2 节）**：7 主模型 + 3 非深度领域适配基线 + 方法对照分层整理与误差逻辑链已形成；Persson GBRT 经全文核实属 1–6 h 短临任务移出日前候选（4.1 节）。
   - **SOTA（已完成，见 4.3、4.5 节）**：MATNet `fw`-only 真实 NWP 适配 87 折全量已完成（总体 14.98%，剔除塌缩折同子集 14.43% 与线性差异不显著、落后 `lgbm_full` +1.18 pp）；Cross-Unet 含历史适配版（14.13%）单列 4.5 节作补充参照。
   - **改进（已完成并收敛，见 4.6 节）**：第 1 轮后处理 MOS/晴空目标/融合（负结果与无显著差异边界）与 MATNet 白天掩码根因干预（证实训练侧全 0 吸引子、揭示欠样本槽位抖动）已完成；第 2 轮物理分解/转置 + NWP 日内上下文特征增强取得显著且跨 3 seeds 一致的正结果（主种子 `f_phys_ctx` **12.75%**，配对改善 −0.185 pp），主动收敛不再追加测试集试探。
3. **后续待决策事项（尚未在主协议定稿中变更）**：
   - 是否将正式主模型从 `lgbm_full` 升级为 `f_phys_ctx`（25 特征增强版）：项目规则规定修改 7 个合法主模型或主结果需用户明确同意；若升级，建议按新主协议 tag 正式归档、更新第 3 节主表并同步 `AGENTS.md` 与登记文件。
   - 外部数据集后续使用边界：外部候选数据集只作数据准备与备查；未来若开启新数据集独立案例，须按第 9 节原则另行取得授权，配齐同期真实起报 NWP 并在独立 `projects/<case_name>/` 下制定独立协议。
4. 工程布局：公共评估在 `core/`（metrics/bootstrap/folds），PVOD 日前案例脚本与 `config.yaml` 在 `projects/pv_pvod_day_ahead/`；数据、预测明细与日志存于本地忽略路径，Git 只放代码、配置与小汇总表。

## 8. 仓库、许可与复现入口

- 新仓库：`https://github.com/yinlb3/renewable-power-forecasting`（Public；代码 MIT，PVOD 数据 CC BY 4.0，第三方源码快照与 PDF 不入库）。
- 数据准备：`python -X utf8 projects/pv_pvod_day_ahead/prepare_data.py --zip <zip路径>`
- 主实验：`python -X utf8 projects/pv_pvod_day_ahead/pvod_forecast.py --tag business_day_ahead --embargo-hours 16`
- 72 h 敏感性：`python -X utf8 projects/pv_pvod_day_ahead/pvod_forecast.py --tag embargo3_n105083 --embargo-hours 72`
- 提前量分析：`python -X utf8 projects/pv_pvod_day_ahead/pvod_lead.py --tags business_day_ahead,embargo3_n105083`
- 仓库自检：`python -X utf8 scripts/repo_check.py`
- 三阶段流水线新增分析/实验脚本（脚本均位于 `projects/pv_pvod_day_ahead/`，以下命令在仓库根目录、已激活的项目 Python 环境（`>=3.13,<3.14`）中运行；各脚本对输出目录有**存在即拒绝覆盖**保护，重新运行时请传新 `--out-dir` 或新 `--tag`）：
  - 基线整理与外生分层诊断：`python -X utf8 projects/pv_pvod_day_ahead/bl_diag.py --out-dir projects/pv_pvod_day_ahead/reports/<新目录>`
  - SOTA 汇总与同子集检验：`python -X utf8 projects/pv_pvod_day_ahead/sota_eval.py --out-dir <新目录>`、`python -X utf8 projects/pv_pvod_day_ahead/sota_sub.py --out-dir <新目录>`；MATNet 原版全量：`python -X utf8 projects/pv_pvod_day_ahead/matnet_baseline.py --out-dir <新目录>`（需本地有 `projects/pv_pvod_day_ahead/local_src/MATNet_src/model_core.py` 与基础 parquet）
  - MATNet 白天掩码干预两组变体：`python -X utf8 projects/pv_pvod_day_ahead/mat_dayloss.py --mask-mode train_only --out-dir <新目录>`（或 `train_and_val`），跨变体对比：`python -X utf8 projects/pv_pvod_day_ahead/dayloss_eval.py --out-dir <新目录>`
  - MATNet 目标 min-max 缩放消融变体（非主结果）：`python -X utf8 projects/pv_pvod_day_ahead/mat_minmax.py --out-dir <新目录>`
  - 改进第 1 轮因子与融合：`python -X utf8 projects/pv_pvod_day_ahead/imp_run.py --out-dir <新目录>`，深度与同 seed 多 seed 分析：`python -X utf8 projects/pv_pvod_day_ahead/imp_deep.py --out-dir <新目录>`（多 seed 输入目录需先以对应 `--seed` 运行 `imp_run.py`）
  - 改进第 2 轮特征增强（主推荐复现项）：`python -X utf8 projects/pv_pvod_day_ahead/imp_feat.py --out-dir <新目录>`，分层/集成汇总：`python -X utf8 projects/pv_pvod_day_ahead/feat_deep.py --input-dir <imp_feat输出目录> --out-dir <新目录>`
- 文献综述：`projects/pv_pvod_day_ahead/literature/pv_forecasting_reviews_2024_2026_cn.md`；本报告详细数字以 `projects/pv_pvod_day_ahead/reports/*/summary.json` 与对应 CSV 为准。

## 9. 候选外部数据集准备与同任务审查结论（2026-12-26 收口：备查备妥，本阶段不做对比实验）

**范围决定**：按既定「本阶段主研究只在 PVOD v5 上做深做透，其余公开数据集做好数据准备即可」原则，本节由原画像与外推计划收敛为同任务审查结论。前序已完成候选公开数据集的下载/抽样、校验与字段/单位/时区/气象来源画像，**未在任何外部数据集上训练或评估任何模型**；原始压缩包、解包表、PDF、xlsx、parquet 与权重只留本地 Git 忽略路径 `projects/pv_pvod_day_ahead/data/public_datasets/`，不入库（本机当前工作克隆若未同步本地大包则只保留已入库的小表）。可追溯入库小表在 `projects/pv_pvod_day_ahead/reports/dataset_analysis/`（`dataset_comparison_summary.csv`、`dataset_profiles_detail.json`、`energyts_provenance_check.json`）；画像脚本为 `projects/pv_pvod_day_ahead/dataset_tools/fetch_public_data.py`、`projects/pv_pvod_day_ahead/dataset_tools/profile_datasets.py`。早期的耗时外推估算文件（`runtime_estimates.csv`）已撤下，不作为本阶段执行计划或引用依据。

**同任务排除依据（为什么不接进来与 PVOD 混比）**：

| 数据集 | 本阶段数据准备状态（真实边界） | 暂不做同任务对比实验的排除依据 |
|---|---|---|
| **GEFCom2014-S** | 官方包 `gefcom2014_mmc1.zip`（126.36 MB，CRC 通过）在数据采集机下载完成，光伏为内嵌 `GEFCom2014-S_V2.zip` | 与 PVOD 同有 NWP（12 个 ECMWF `VAR`），但为 **1 h 分辨率**（非 15 min）、**3 个匿名站无经纬度/无倾角/无容量 MW**（无法精确算 `cosz/cs_index` 与统一 `cosz>cos85°` 掩码）、目标 `POWER` 为 **0–1 容量因子**、辐射为 **J/m² 累积量**需差分、**无 `run_time` 列**（起报 cutoff 只能靠竞赛文字假设，且时区非 BJT 业务窗口）；`benchmark{k}.csv` 是分位数提交非真值。硬接需重写特征与掩码，回答的不再是同一问题 |
| **FETS** | `FETS_Dataset.zip`（506.20 MB，MD5 通过）在数据采集机下载完成 | 三类天气混放：`_ecmwf_single_runs` 有真 `run_time` 但每坐标仅约 1.5–2 个月起报窗；`_era5_full` 是再分析、`_histfc_full` 是短 lead 拼接历史预报；目标为德/丹/法**全国聚合 MW**（平滑非单站）或竞赛簇 **30min 电量 MWh** |
| **EnergyTS** | `EnergyEVA_Timeseries_Dataset.zip`（227.02 MB，MD5 通过）在数据采集机下载完成，含 4 个光伏子集 | 其中 `solar/pvod.parquet` 经数值取证（`energyts_provenance_check.json`）**就是 PVOD 自身切片的子集**：仅 **59 个站-月片段**（142,085 点），非完整连续电站序列；存在严重列名/单位陷阱（`ghi=nwp_globalirrad`，但 **`dhi` 实为 `nwp_directirrad`（DNI）**，跨子集 `ghi` 单位 W/m² 与 kW/m² 差千倍；`datetime` 为无时区 UTC 字符串需 +8 h）。拿它当「外部独立数据集验证」是同源自重复 |
| **PVDAQ** | 抽样准备完成（总表 + 3 站/全年样本共约 21.75 MB；全库 CSV 约 1.22 TB 不全下） | **本身完全无 NWP**，做 NWP-based 须外配同期起报 GFS（免登录桶 `noaa-gfs-bdp-pds` 实测约 2021-06 起）并重做空间插值；1,860 个独立站中仅 **10 站 ≥1 MW**、1,456 站仅 2 个通道；逐站功率单位（W/kW）与 `calc_scale` 缩放（漏乘差 2000 倍）、时区格式混杂、`-99999` 哨兵与缺测（14201 GHI 缺 43.26%）使清洗工程独立成一套协议 |
| **DKASC** | 仅第三方日聚合镜像 4 个 CSV（0.66 MB）；**官方 5 min 原始数据未下载** | 官方导出强制姓名/邮箱/**Google reCAPTCHA** 且限制未授权超 **5,000 cells** 分发，按规则未绕过；本身**无 NWP**，且 2018–2019 早期时段不在免登录 AWS GFS（2021-06 起）覆盖内；现有镜像为**日均功率**丢失日内曲线（自带 `Next Power` 仅可作标签） |
| **MIPV-NWP-PINN** | `data.rar`（7.68 MB）已解包；6.25 GB FNL 与 3.65 GB WRF 大文件未拉 | 实测功率只有 **2020-06-02~07-30（约 879 h）**，按 30 训练天月滚动规则几乎无法成折；气象为 **FNL 分析场驱动的自行运行 WRF 事后模拟**（非业务起报归档），`PVW` 单位标注不清 |
| **PIMBN** | 8.10 MB 代码/结果/权重包已下载；**设计矩阵与原始数据未在 Zenodo 公开** | 目标功率是由实测 GHI 经物理链推算的 **`irradiance-derived` 功率（非实测功率）**；`data_interim.zip`/`data_raw.zip` 公开记录缺失，无法核验与立基准 |
| **SOLETE** | **未下载**：Figshare 脚本返回 HTTP 403，按反爬规则停手，待人工浏览器下载（60min 单文件仅 1.20 MB） | 仅 1 个 **10 kW** 微型阵列（与 MW 站差 3 个量级）、无 NWP，且 2018–2019 时段不在免登录 AWS GFS（2021-06 起）覆盖内；与 PVOD 不同量级不同任务口径 |
| 其他排除项 | `PVOutput & DWD ICON-EU` restricted 需机构申请+商业订阅，跳过；`SDWPF` 气象为 ERA5 再分析，排除 | 权限受限或再分析非真实业务 NWP 预报 |

**与「无 `run_time` 列」的区分说明**：PVOD 自身也没有逐行 issue 时间戳（靠补充材料 Note 2 的 WRF `+28~54 h` 窗口还原，见第 7 节限制 3），因此外部数据的排除依据**不是单看有没有 `run_time` 列**，而是「分辨率/目标物理量/坐标与掩码/气象真实性或可用存档/样本框」组合后无法在不改协议的前提下保持同一个 NWP 日前问题。

**单数据集局限与后续独立案例原则**：当前主结论基于单一公开数据集 **PVOD v5（10 站、约一年、15 min）**，跨年份与跨数据集泛化尚未实证；与其为不兼容数据集临时改协议、重定义特征硬凑对比，不如如实把跨数据集泛化列为后续工作——未来确有条件时，在独立 `projects/<case_name>/` 下配齐**同期真实起报的存档 NWP**、单独定义协议并单独评估（如需补 SOLETE 单文件下载与 DKASC 许可确认，届时由用户单独授权处理）。
