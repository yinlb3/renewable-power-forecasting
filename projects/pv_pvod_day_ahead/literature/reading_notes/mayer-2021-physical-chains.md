# Mayer & Gróf (2021) — 32,400 物理模型链比较（摘抄与适配核对）

- **身份**：Mayer, M. J., & Gróf, G. (2021). *Extensive comparison of
  physical models for photovoltaic power forecasting*. Applied Energy,
  283, 116239. DOI `10.1016/j.apenergy.2020.116239`（18 页；期刊 CC-BY）。
- **本地文本**：`projects/pv_pvod_day_ahead/literature/text/Mayer M et al - 2021 - ...forecasting.txt`
  （含少量 NUL 字节与 Elsevier 字体符号乱码，`paper_digest.py` 清洗）。
- **页码约定**：`p.X` 为本地 PDF 页序，与期刊文章内页码一致（p.1–18）。
- **摘抄方法**：`paper_digest.py --profile baseline` 抽取证据后，用
  `paper_reader.py find` 定点核对 2.1–2.7 模型表（Tables 1–7）、第 3 节
  NWP 输入、3.5 编码规则与 Table 15 结果表；并对照了本仓库现有
  `projects/pv_pvod_day_ahead/baselines/physical_chain.py` 与 `config.yaml`。
- **项目角色**：当前只有**简化适配版**（`adapted_physical_baseline`）
  统一协议结果：nRMSE_cap **19.05%**（95% CI 18.50–19.58），代码
  `physical_chain.py`，结果在 `projects/pv_pvod_day_ahead/reports/physical_business_day_ahead/`。
  **不是** 32,400 链完整复现。

## 1. 原文输入、NWP 口径与模型链七步（第 2–3 节）

- **七步物理链（p.3，Fig.1 与正文）**：在太阳位置计算辅助下依次为：
  (i) GHI 分离为直射与散射（separation，`C`）；(ii) 水平到倾斜面转置
  （transposition，`D`）；(iii) 入射角反射损失（reflection/IAM，`R`）；
  (iv) 电池温度（cell temperature，`T`）；(v) 组件效率/性能
  （module performance，`P`）；(vi) 遮挡损失（shading，`S`）；
  (vii) 逆变器效率（inverter，`I`）。
  **组合总数 = 9 × 10 × 3 × 5 × 4 × 2 × 3 = 32,400**（笛卡尔积，p.2–3）。
- **分离模型何时可跳过（p.3，2.1 节末）**：原文规则是“**当 NWP 数据集
  不仅提供 GHI，而且同时提供其 beam（DNI）和 diffuse（DHI）两个分量时，
  分离模型可跳过，从转置步开始计算**”。风速不是硬性必需：若 NWP 无风速，
  模型仍可用且精度仅轻微下降（p.3 引用 Section 4.6 结论）。
  - **重要事实核对**：原文本研究实际使用的 NWP 只取了 **3 个变量**：
    **(i) GHI、(ii) 2 m 气温、(iii) 10 m 风速**（p.6 正文明确列出），
    所以原文 32,400 链**全部包含 `C` 分离模型、没有跳过分离**。
- **本研究 NWP 来源与时效窗口（p.6）**：局地高分辨率非静力中尺度模式
  （ALADIN 类区域模式，覆盖喀尔巴阡盆地，水平分辨率 2.5 km），GHI 由
  ECMWF 辐射传输模型计算；每日 **00 UTC 起报**，预报时效 **48 h** 到
  次日午夜，时间分辨率原生 **15 min**（与发电计划分辨率一致，功率计算
  时无需插值或重采样）。
  - **DA 与 ID 的切分（p.6）**：48 h 窗口分为 `0–24 h`（起报当日的
    **intraday 日内窗口 ID**）与 **`24–48 h`（起报次日的 day-ahead
    日前窗口 DA）**，电站运营商用 DA 部分做日前市场发电计划申报。
  - 与我方 PVOD 业务链对照：两者业务使用时点其实都对应目标日前一天
    上午（Mayer 是 00 UTC 起报即北京 08:00 可用起报信息，报次日
    00–24 UTC；我方 PVOD 是 `D−1` 08:00 BJT 业务使用，但 WRF 用
    `D−2` 12 UTC 起报，故目标日 `D` 的 lead 为 **28–52 h（WRF 窗口
    28–54 h）**，比 Mayer 的 24–48 h 略长，属不同 NWP 起报节奏）。
- **16 个验证电站**：全文对 **16 个光伏站**（匈牙利 Pécs 等案例，见
  Table 8 与各站设计参数）验证不同模型链表现；地面反照率统一固定
  **albedo = 0.2**（p.4，2.2 节）。

## 2. 各步骤全部模型编号（Tables 1–7，p.4–6，逐字核对）

- **C：分离模型（Table 1，9 个）**：`C1` ERBS (1982)；`C2` SKARTVEIT
  (1987)；`C3` DISC (Maxwell 1987)；`C4` DIRINT (Perez 1992)；`C5`
  DIRINDEX (Perez 2002)；`C6` **BRL** (Ridley et al. 2010)；`C7`
  ENGERER (2015)；`C8` STARKE (2018)；`C9` ABREU (2019)。
  （BRL 等需气压/水汽 W 或晴空辐照的模型在缺参数时用通用 bin 或文中
  指定晴空模型配合，如 INEICHEN-PEREZ、THRELKEL-JORDAN。）
- **D：转置模型（Table 2，10 个）**：`D1` **LIU-JORDAN** (1961，各向同性)；
  `D2` STEVEN；`D3` HAY；`D4` WILLMOT；`D5` SKARTVEIT；`D6` GUEYMARD
  (1987，含 Erratum)；`D7` MUNEER (1990)；`D8` KLUCHER (1979)；
  `D9` PEREZ (1988)；`D10` REINDL (1990)。（文献中 Perez 常被引为总体
  最佳转置，但本文全 NWP 链测试里 LJ 等简单模型表现差异见结果节。）
- **R：反射/IAM 模型（Table 3，3 个）**：`R1` **None（不计 IAM 损失）**；
  `R2` **MARTIN-RUIZ** (2001，多晶组件经验参数)；`R3` **PHYSICAL**
  (Marion 2017 物理光学模型，未镀膜玻璃表面 **n = 1.526**)。
- **T：电池温度模型（Table 4，5 个）**：`T1` **NOCT** (Ross 1982，
  输入组件面辐照 `G_PV` 和环境气温 `T_a`，**T_NOCT 取组件数据表值**)；
  `T2` KING (2004)；`T3` FAIMAN (2008，`U₀=30.02, U₁=6.28`)；
  `T4` MATTEI (2006)；`T5` SKOPLAKI (2008)。
  **风速高度换算**：组件高度风速 `vm` 用幂律 **指数 0.25** 从 NWP 风速
  换算（p.5）。NOCT 与简单模型倾向导致功率预测方差偏低（underdispersion，
  p.9–10 讨论）。
- **P：组件性能模型（Table 5，4 个编号）**：`P1` **EVANS** (Evans et al.
  1977，效率-温度模型，**温度系数 β 取自组件 datasheet**)；`P2` **HULD**
  (2011)；`P3` **SINGLE DIODE 4**（De Soto 单二极管，由 datasheet STC
  I-V 参数估计并带 200 W/m² 相对效率 96.5% 约束）；`P4` **SINGLE DIODE 5**
  （同 De Soto 路线，另假设 `Rsh,STC = 400 Ω`）。注意 `P3/P4` 需要 STC
  I-V 与拟合细节参数，非纯几何输入。
- **S：遮挡模型（Table 6，2 个）**：`S1` **None（无遮挡）**；`S2`
  **DIRECT SHADING**（Mayer & Gróf 2020 直接遮挡几何计算，不含散射遮挡）。
- **I：逆变器效率模型（Table 7，3 个）**：`I1` **CONSTANT**（**取逆变器
  数据表的欧洲效率 European efficiency** 作恒定效率，不是固定写死
  0.96 的规定值）；`I2` QUADRATIC；`I3` DRIESSE (2008)。
- **未建模的其他损失（2.8 节）**：上述七步未覆盖部分其他损耗（如部分
  光谱/线路/不可用性损失，具体见 p.6 2.8 节），作者指出平均存在轻微
  低估与约 8% 的方差低估（方差比均值约 91.9%，p.9）。

## 3. 指标口径、参考基准与核心结果（重点防混比）

- **误差归一化分母（p.8，3.4 节正文）**：`nMAE`、`nMBE`、`nRMSE` 的
  分母 **`Pmean` 是白天平均功率（平均功率归一化 mean-normalized）**，
  各站 `Pmean` 值列在 Table 9；白天平均功率仅约为装机 DC 容量的
  **28%–32%**，原文特别提醒：**容量归一化的误差百分比还不到本文
  mean-normalized 指标的三分之一**，与其他论文比较时务必注意！
  （换算示例：本文 DA nRMSE 约 45%–48%，乘约 0.28–0.32 折算成容量口径
  大约只有 **13%–15%**，所以绝不可把原文 47.6% 与我方 12.93% 直接比。）
- **参考基线与 skill（p.8–10）**：计算两种 skill score——相对
  **persistence（后缀 `p`，`s_p`）** 与相对**最优 climatology-persistence
  组合参考（后缀 `cp`，`s_cp`）**，参考方法 nRMSE 也在 Table 9。
  作者引用“persistence skill 高于 40% 即属良好预测”的判据（p.10）。
  另有 `F` 列（方差比 variance ratio，衡量预测波动幅度还原度）。
- **模型链间总体差异（p.10，16 站与两时效平均）**：
  - nMAE（均值口径）跨链范围约 **28.3%–32.6%**；nRMSE 跨链平均范围约
    **46.1%–52.1%**（最好与最差链相对差约 12%）。单站差异更大（如 Pécs
    站 nMAE 变化 28.0%–36.4%、nRMSE 变化 21.1%–35.7%，p.10）。
  - 相对 persistence 的 skill `s_p` 范围约 **33.6%–41.2%**，相对
    climatology-persistence 的 `s_cp` 约 **25.9%–34.4%**。
  - **哪个步骤最重要**：转置（transposition，`D`）和分离（separation，
    `C`）对链间误差方差贡献最大；**逆变器模型 `I` 影响最小**（摘要与
    正文结论一致）。
- **关键编码链性能（Table 15，PDF p.14，均值口径）**：

| 链描述 | 编码 | DA nMAE | DA nMBE | DA nRMSE | DA s_p | DA s_cp |
|---|---|---:|---:|---:|---:|---:|
| Simple（简单基准链） | `C1D1R1T1P1S1I1` | 31.6% | −2.3% | 48.1% | 40.6% | 33.2% |
| Overall best（按 nRMSE） | `C6D1R3T1P1S2I1` | 30.9% | −4.1% | 47.6% | 41.2% | 33.8% |
| Overall best（按 nMAE） | `C8D10R3T2P1S2I2` | 29.6% | 2.5% | 49.0% | 39.4% | 31.8% |

  （注：抽取文本里负号 `-` 偶有换行粘连如 `−4.1%` 显示为前导空格，符号
  方向以原文 MBE 列为准，引用前可回 PDF p.14 图面确认正负号；nRMSE 与
  nMAE 数值清晰无误。）
  - ID（日内 `0–24 h`）对应 nRMSE：Simple **45.2%**、Overall best
    nRMSE 链 **44.7%**。
  - **核心结论对项目最有用的一点**：简单链 `C1D1R1T1P1S1I1` 的 nRMSE 与
    从 32,400 链中选出的总体最优 nRMSE 链**只差约 0.5 个百分点**
    （48.1% vs 47.6%，ID 45.2% vs 44.7%），远好于各自逐站挑“最优链”
    的测试集选择上限。**这直接支持我们不在 87 折测试集上运行 32,400 链
    选优、而采用固定简单链做领域参照的做法。**

## 4. 与我方 `physical_chain.py` 简化适配版的对照

- **一致或接近原文模型库的部分**：
  - 转置用 **Liu-Jordan 各向同性**（对应 `D1`），地面反照率 **`albedo =
    0.2`**（与原文 p.4 固定值一致）；
  - 电池温度用 **NOCT 模型**（对应 `T1` 结构，但原文 T_NOCT 取各站
    datasheet 值，我方统一固定 `noct_c = 45.0`）；功率温度系数
    `gamma_pdc = -0.004/°C` 属固定线性温度响应（接近 `P1` EVANS 思路，
    但原文 EVANS 的 β 取各站 datasheet，我方无逐站 β 故统一固定）；
  - 遮挡取 **None**（对应 `S1`）；
  - 逆变器取恒定效率 `0.96`（对应 `I1` CONSTANT 的形式，但数值 0.96 是
    我方固定假设而非各站 datasheet 欧洲效率）；
  - 预测裁剪到 `[0, cap_mw]`（统一协议后处理）。
- **与 Simple 链 `C1D1R1T1P1S1I1` 的两处明确偏离（须如实写为适配）**：
  1. **分离步骤**：Simple 链用 `C1`（ERBS），我方跳过分离，利用 PVOD
     NWP 同时有 GHI 与 **DNI（`nwp_directirrad`）** 的条件做几何闭合
     `DHI = max(GHI − DNI×cosz, 0)`。PVOD 原文 p.3 正文已确认
     `nwp_directirrad` 对应 **DNI（法向直射）**，故乘 `cosz` 转水平直射
     再闭合在几何定义上成立；但这满足的是原文“需同时有 beam 和 diffuse
     才能严格跳过”之外的**自算 DHI 闭合适配**，不等同于 ERBS 分离器。
  2. **反射 IAM 步骤**：Simple 链用 `R1 = None`，我方加了 **`R3` 类物理
     IAM（Marion 2017，`iam_n = 1.526` 等参数，`iam_k=4.0`）只作用于
     直射分量**——这其实是向 `Overall best` 链里的 `R3` 靠拢，但与
     `C1D1R1T1P1S1I1` 不完全一致，命名仍是自定义简化适配链。
- **结果指标与参照换算**：我方结果 `19.05%` 是**铭牌容量归一化
  `nrmse_cap_pct`、15 min 粒度、目标日白天 `cosz > cos85°`**，不要与
  原文 Table 15 的 48.1% 做任何数值差比较；原文 48.1% 按白天均值归一
  化后折合成容量口径约 13.5%–15.4%（仅粗略量级估算，实际 `Pmean/cap`
  依站而异，精确折算需 Table 9 的逐站 `Pmean`）。
- **后续建议**：按上一轮实验计划讨论结论，物理链保持固定链、不做
  32,400 测试集选优；若要让它在文献谱系上更干净，可在两条明确标签的
  固定配置中选其一（二选一固定后不再按测试 nRMSE 改）：
  - 保持现有配置不动，只把文档里“Simple 链”字样改为“简化物理链适配
    （Liu-Jordan + 物理 IAM + NOCT + 线性温度系数 + 恒逆变器）”，并补查
    19.05% 偏高、与 `nwp_direct` 相关系数达 0.966 的原因（重点查逐站
    倾角解析 `Array_Tilt` 是否混入了方位角、以及单二极管/EVANS 前的
    组件面积/功率换算系数是否正确，例如是否把效率公式同时乘了容量又
    除了面积）。
  - 原文 `P1` EVANS 是“效率”模型，物理链最终功率是 `G_POA × 组件面积
    或额定容量系数 × η(T)`：若换算时漏掉容量/额定辐照比例尺，输出量纲
    会偏离 MW。现有预测与 `nwp_direct` 相关 0.966 且 nRMSE 达 19.05%，
    建议在后续复核时优先检查这一步的量纲换算，而不是换物理模型。
