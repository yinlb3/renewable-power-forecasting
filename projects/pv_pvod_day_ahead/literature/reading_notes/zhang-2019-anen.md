# Zhang et al. (2019) — Solar-Time AnEn（AnEn 领域基线摘抄与核对）

- **身份**：Zhang, X., Li, Y., Lu, S., Hamann, H. F., Hodge, B.-M., &
  Lehman, B. (2019). *A Solar Time Based Analog Ensemble Method for
  Regional Solar Power Forecasting*. IEEE Transactions on Sustainable
  Energy, 10(1), 268–279. DOI `10.1109/TSTE.2018.2832634`（本地 PDF 为
  IEEE Xplore 正式版，12 页；非深度、无官方公开代码）。
- **本地文本**：`projects/pv_pvod_day_ahead/literature/text/Zhang X et al - 2019 - ...Forecasting.txt`。
  **页码约定**：`p.X` 为本地 PDF 页序；对应期刊页码 = PDF 页码 + 267
  （PDF p.4–5 对应期刊 p.271–272，PDF p.7 对应期刊 p.274）。
- **摘抄方法**：`paper_digest.py --profile baseline` 提取证据后，用
  `read` 定点核对 III.A（Algorithm Description）式 (1)–(5) 与表注，
  并逐行比对了本仓库现有实现 `projects/pv_pvod_day_ahead/baselines/anen_baseline.py`。
- **项目角色**：当前**唯一已完成的完整非深度领域统一协议基线**
  （我方结果：nRMSE_cap **14.343%**，95% CI 13.88–14.83，n=105,083，
  87 折；代码 `anen_baseline.py`，结果目录
  `projects/pv_pvod_day_ahead/reports/anen_business_day_ahead/`）。

## 1. 原文问题设定与输入特征

- **任务是区域聚合预测，不是单站**：美国马萨诸塞州东南部 SEMA 区域
  （纬度约 41.5°N–42.5°N，经度约 69.95°W–71.83°W，p.3），区域总装机
  **252 MW**；选取公开实测数据的 **111 个代表站、合计 9.30 MW**
  （约占 4% 容量，作者引述抽样放大不确定性约 1%），先按经纬度/地理
  位置聚成 **15 个 cluster** 各自预测，再求和得到区域总功率
  （p.3–4，A/B/D 节）。单站测试另在 V.E 节报告（p.10）。
- **NWP 数据源（p.3–4，B. Data Collection）**：同时使用三个公开 NWP：
  - NAM：12 km 分辨率（Lambert 投影网格），每日 00/06/12/18Z 起报；
  - GFS：约 13 km 分辨率，每日四次起报、前 120 h 逐小时输出；
  - SREF：NCEP 短期集合 + 滞后 3 h 的业务 WRF-NAM，共 22 个成员，
    每日 03/09/15/21Z 每 6 h 输出，3 h 间隔到 87 h（p.3–4）。
  原始预报间隔被处理用于与目标小时对齐（文中称 hourly day-ahead NWP
  用于与历史相似日比较）。
- **匹配用气象变量（4 个）**：**GHI、DNI、DHI 三种辐照 + 2 m 气温 T**
  （式 (4) 与 p.6 式 (8) 黑箱表达 `P_i = B(t_solar, δ, GHI, DNI, DHI, T)`；
  原文明确说比只用 GHI 更好的是同时纳入 GHI、DNI、DHI，p.6 Discussion）。
  天文/时间特征：**最近整数太阳时 `th_solar`**（Nomenclature p.1 定义：
  nearest rounded solar hour）和**地球赤纬角 `δ`**（Earth declination
  angle；月/日序 `Dn` 以 1 月 1 日为 `Dn = 1`）。
- **坏数据清洗（p.4，II.C）**：剔除缺测与格式不符数据；示例规则含
  辐照极低时功率标称满值、AC 功率超装机/阈值（文本片段显示超 5% 阈值
  字样）或高辐照下功率极低（<0.1% capacity）等标记为坏数据。具体阈值
  细节跨栏断句，若需逐字引用回 PDF p.4 核对。

## 2. 核心算法三步（p.4–5，III.A，式 (1)–(5)，已逐式核对）

- **Step 1 构建候选池 `I`**：要求与目标时刻 `tg` 的**最近整数太阳时
  相等**，即式 (1)：
  `|th_solar(tg) − th_solar(i)| <= 0`（等号筛选同整数小时槽）。
  再按季节接近度二选一：
  - HDC（式 2，历史日序变化限制）：`0 < Dn(tg) − Dn(i) <= τ_D`
    （只取日期早于目标日、且日序差不超过 τD 的样本）；
  - **EDAC（式 3，本文采用算法）**：
    **`0 < |δ(tg) − δ(i)| <= τ_δ`**（赤纬角绝对差大于 0 且不超过 `τ_δ`）。
- **Step 2 天气相似度检索最近 N 个样本**（式 4）：
  在候选池 `I` 内最小化如下代价（**未归一化的 L1 绝对差加权和**）：
  `cost = a₁ × (|GHI_tg − GHI_i| + |DNI_tg − DNI_i| + |DHI_tg − DHI_i|)`
  `      + a₂ × (|T_tg − T_i|)`。
  - `a₁` 为辐照项总权重，`a₂` 为气温权重；原文强调 `a₁=0` 退化为纯温度
    匹配、`a₂=0` 退化为纯辐照匹配。
  - 因为是绝对物理量直接相加（W/m² 量级约几百至上千，温度 °C 量级约
    几至二十），`a₁=200` 与 `a₂=1` 组合下辐射差与温度差按设定权重平衡，
    移植时**不得擅自改成 z-score 标准化距离**（那会变成另一个方法）。
- **Step 3 功率加权合成**（式 5）：
  `Pf(tg) = Σ_{n=1}^{N} b_n × Pm(în)`，取候选中按距离最近排序的 N 个
  历史实测功率；权重规则固定为：
  **最近样本权重 `b₁`，其余 `N−1` 个平分剩余权重 `b_n = (1−b₁)/(N−1)`**，
  且约束 `0 < b_n < b₁ < 1`（即 `b₁ > 1/N`）。
- 原文参数哲学：明确说 `τ_δ, τ_D, a₁, a₂, N, b_n` 可针对具体地点用充分
  历史数据优化；`τ_δ` 小则季节条件更相似但候选池变小、易找不到足够
  相似天气。原文 Table II/III 给出的是各 NWP 的经验参数（empirical
  parameter settings）。

## 3. 指标与原文主要结果

- **NMAE / NRMSE 分母（p.7，Table II 上方文字）**：`n` 为预测白天小时
  数，`Pf`、`Pm`、`Capacity` 分别代表预测 AC 功率、实测 AC 功率和
  **DC 容量（DC capacity）**（区域聚合或单站 DC 容量），误差仅统计
  白天时段；归一化分母是 DC 容量（与我方分母 `cap_mw` 铭牌容量口径
  接近，但我方是 MW 铭牌交流/铭牌容量字段）。
- **forecast skill**：与 persistence 比较，`skill = 0` 表示与
  persistence 误差相同，最大 1.0 为无误差（p.9，IV.D）。
- **原文数值（SEMA 区域聚合，非单站）**：
  - 未混合（blending 前）单 NWP：EDAC 与 HDC 的 **NRMSE 为
    8.311%–8.669%，NMAE 为 5.270%–5.514%**（p.7–8，Tables II–III 正文
    引用，跨 NAM/GFS/SREF 三源与两算法范围）。四季中夏季最好、春季
    最差（春季最好仍约 NMAE 5.843%、NRMSE 8.863%，p.8–9）。
  - 三 NWP 混合（Blending，按区域预测 GHI 分箱、每箱宽 100 W/m²、
    450 W/m² 落在 400–500 bin 内回归 `c₁–c₃` 系数，>1000 W/m² 归入
    900–1000 箱，p.8）：EDAC 混合后达 **NMAE 4.659%、NRMSE 7.356%**
    （HDC 混合 NMAE 4.751%、NRMSE 7.495%；简单等权混合约 NMAE
    4.912%、NRMSE 7.842%）。
  - 对比基线（IV.D，p.9–10）：设 Baseline 3 为 SVM 模型等，本文方法
    相对 persistence 的最高 forecast skill 为 **0.61（NMAE 与 NRMSE
    口径均为 0.61）**。
- **这些数字为何不能与我方 14.343% 直接比**：原文是 252 MW **区域聚合
  111 站求和 + 三 NWP 混合**，空间平滑效应极强；我方统一协议是**单站
  逐点 15 min 功率、单套 WRF NWP 无混合**，区域 vs 单站的 NRMSE 不可混比。

## 4. 与现有 `anen_baseline.py` 逐项核对结果（含待人工核查项）

- **已核对一致（公式与代码逐行确认）**：
  - `solar_hour`：`floor(solar_hour + 0.5) % 24` 四舍五入最近太阳时，
    训练候选按 `train['solar_hour'] == hour` 严格同槽筛选（对应 Eq.1）；
  - 赤纬差：代码 `delta = np.abs(c_decl - t_decl)`，`eligible =
    (delta > 0) & (delta <= tau)`，**与 Eq.3 的 `|δ(tg)−δ(i)|` 一致**
    （确认没有漏 `abs`）；
  - 距离：`a1*(|ΔGHI|+|ΔDNI|+|ΔDHI|) + a2*|ΔT|`（`nwp_globalirrad`、
    `nwp_directirrad` 与闭合 DHI），未做额外标准化，与 Eq.4 一致；
  - 加权：`k == 1` 取唯一最近样本，否则 `b1*y0 + (1-b1)*mean(y_1..k-1)`，
    与 Eq.5 及权重分配规则一致（注意 Eq.5 文字定义 `b_n=(1−b1)/(N−1)`，
    等价于 `mean` 乘 `(1-b1)`）；
  - `config.yaml` 的 `anen` 固定参数为 `tau_delta_deg: 13.5`、
    `a_irradiance: 200.0`、`a_temperature: 1.0`、`n_analogs: 5`、
    `closest_weight: 0.3`（单 NWP EDAC、不调参）。
- **属于统一协议适配、非原文逐项复现的部分（已在报告与 summary 披露）**：
  - 原文用 NWP 自带 DHI 或同时输入三种辐照，PVOD 自带 NWP 只有 GHI 与
    DNI，DHI 用 `max(GHI − DNI×cosz, 0)` 几何闭合（代码 `nwp_dhi`）；
  - 赤纬角代码用正弦近似 `δ = 23.5° × sin(360/365 × (doy_local − 81))`
    （原文 Nomenclature 只写 `δ` 符号未单列计算公式，此处为常用近似式）；
  - 候选池为空（`n_eligible == 0`）时回退到该太阳时全部训练样本
    （当前运行共 **165 条、分布 8 折**触发 `edac_fallback`）；原文未写
    空池回退规则；
  - 预测裁剪到 `[0, cap_mw]`（对齐主协议 7 模型统一物理上下界；裁剪前
    原 nRMSE 为 14.376%，裁剪后 14.343%）；训练候选池由统一协议限制在
    `valid_bjt < train_cut_bjt`，不使用未来数据。
- **Table III 图片参数目视复核（2026-12-25 已完成，一致）**：Table III
  表体为嵌入图片（文本层抽不出单元格数字），已渲染本地 PDF 第 7 页
  （期刊 p.274）整页图片直接目视核对：EDAC **NAM 行**为 `τ_δ = 13.5°`、
  `a₁ = 200`、`a₂ = 1`、`N = 5`、`b₁ = 0.3`（相邻 GFS 行为 `15.5°/8/0.2`、
  SREF 行为 `14°/6/0.2`，未串行）。与 `config.yaml` 中
  `tau_delta_deg: 13.5`、`a_irradiance: 200.0`、`a_temperature: 1.0`、
  `n_analogs: 5`、`closest_weight: 0.3` 完全一致（代码中 `a_irradiance`
  对应 `a₁` 辐照
  距离权重、`a_temperature` 对应 `a₂` 温度距离权重）。
- **Nomenclature 勘误提示**：PDF p.1 Nomenclature 里 `DHI`/`DNI` 的
  英文释义行出现了互换排版（`DHI Direct normal irradiance` 字样），但
  正文和式 (8) 及 `GHI = DHI + DNI` 语境表明标准含义仍为 DHI=散射水平、
  DNI=法向直射，现有代码用法无误。
