# Liu et al. (2025) — CDG（NWP 校正 + 域泛化，PVOD 领域候选摘抄）

- **身份**：Liu, M., Lai, Z., Fang, Y. et al. (2025). *Day-ahead photovoltaic
  power forecasting based on corrected numeric weather prediction and
  domain generalization*. Energy & Buildings, 329:115212. DOI
  `10.1016/j.enbuild.2024.115212`（本地 PDF 15 页，PDF 页码 `p.X` 与期刊
  页脚页码一致，如 p.3 页脚标 3、p.7 页脚标 7）。
- **官方代码**：Data availability（p.13）仅写 `Public datasets were used`
  （脚注给 PVOD ScienceDB 链接），**未提供模型代码仓库**。
- **摘抄方法**：`paper_digest.py --profile deep` 证据包 + `read --page
  3,7` 直接核对 Table 1–2 字段清单、式 (12) 指标归一化、式 (10)–(11)
  跨域损失权重与 4.1 网格搜索参数。
- **项目角色**：`field_baseline_candidate`（时间切分最明确的 PVOD 领域
  论文，但结构最复杂、无官方代码、测试期仅末期一个多月单季节；更适
  合做**原设置参考列**，而非优先统一 87 折复现对象）。

## 1. 数据集、站点与特征清单（2.1 节，p.3，Tables 1–2）

- **选用 6 个 PVOD 站（Table 1）**：站号 **0、1、2、4、7、8**（即 PVOD
  `station00`（6.6 MW）、`station01`（20 MW）、`station02`（17 MW）、
  `station04`（20 MW）、`station07`（20 MW）、`station08`（20 MW）），
  作者称它们为历史记录最多的 6 站。坐标与 `metadata.csv` 一致。
- **重要时区线索（Table 1 的 from 日期）**：Table 1 写 `station 0` 从
  `2018/8/15` 起（302 天）、`station 1/4/7/8` 从 `2018/6/30` 起（348
  天）、`station 2` 从 `2018/7/22` 起——**这些又是 UTC 日期字符串**
  （`station01` 北京时实际 2018-07-01 00:00 起，对应 UTC 2018-06-30
  16:00）。与 Cross-Unet 2026 的 Table 1 完全同源，说明多位 PVOD 二
  次研究者直接拿原始 CSV 的 **`date_time`（UTC 列）当本地日**切分
  样本！因此 CDG 的“一天 T=96 步”和“次日 `y`”很可能是 **UTC
  00:00–23:45 的自然日**，而非北京时自然日。在与我方 `valid_bjt`（北
  京时）协议对照时必须核查这一点，否则目标日错位 8 小时。
- **NWP 物理配置细节（p.3 正文，补充 PVOD WRF 信息）**：PVOD NWP 为
  WRF **ARW v3.9.1**，每日运行一次，水平网格 **4 km**，垂直 **45 个
  地形跟随（Eta）气压层**（地面至 70 hPa），初值为 **ECMWF 在 12 UTC
  分发的 0.125°×0.125°、3 小时间隔**的全球预报（与 PVOD WRF `D−2`
  12 UTC 起报、lead 28–54 h 链一致）。
- **选用特征（Table 2，p.3）**：
  - **NWP 用 6 个（不是 7 个）**：`nwp_globalirrad`、
    `nwp_directirrad`、`nwp_temperature`、`nwp_humidity`、
    `nwp_windspeed`、`nwp_pressure` —— **去掉了风向
    `nwp_winddirection`，保留了气压 `nwp_pressure`**（与 Cross-Unet
    保留风向去掉气压恰好相反）。
  - **LMD data 组下列了 6 行**：5 个 LMD 气象 `lmd_totalirrad`、
    `lmd_diffuseirrad`、`lmd_temperature`、`lmd_pressure`、
    `lmd_windspeed` **以及 `power`（solar power generated，功率本身
    被作者列在 Table 2 的 LMD data 类别下）**！这造成一个原文歧义：
    历史输入 `x^m` 的特征维数 `M`（LMD 特征数）究竟是 **5（仅气象，
    `power` 只作预测标签）还是 6（含历史实测功率）**，正文未单列 M
    数值。若做适配实现，必须显式声明所选 M（建议先做不含功率的
    `M=5` 作为气象输入口径，若要严格核对 `M=6` 需查作者是否后续开
    源补充代码或邮件确认），并在笔记/配置中写明。

## 2. 问题定义与输入张量（2.2 节，p.3）

- 给定**过去 `W` 天**的历史 LMD 数据 `x^m ∈ R^{W×T×M}`、**过去 `W`
  天的历史 NWP 数据** `x^p ∈ R^{W×T×P}`，以及**次日 NWP 数据**
  `x^{p0} ∈ R^{T×P}`，预测**次日 PV 功率 `y ∈ R^T`**。
- **`W = 14` 天（定稿值）**，`T = 96`（p.7 明确：“data are collected
  every 15 minutes, the data length in one day is T=96”——即**每日全
  天 96 个 15 min 步，没有写 `cosz` 白天过滤**）。
- 业务时点风险：历史 14 天 LMD（甚至 NWP 历史预报对齐对应实测日）
  的“最后一日”在定义上是目标日的前一天 `D−1` 整日（00:00–24:00），
  在业务使用时点 **`D−1` 08:00 BJT 下，`D−1` 08:00 之后的 LMD 尚未
  观测**！因此 14 天历史 LMD 窗不能直接把最后一天算成 `D−1` 全天，
  合法迁移必须把第 14 天的 LMD 截断在 cutoff 前（即取 `D−1` 00:00–
  08:00 共 32 步 + 更早 13 个完整日，或按滚动 14×96 小时序列直接截
  到 `D−1` 08:00 且形状对齐——注意原文是按**日张量 `W×T`** 对齐时
  刻组织的，截断后张量对齐需重新设计并在适配文档写明）。

## 3. 动机、方法与三项损失（第 2.3、3.1–3.5 节）

- **动机数据观察（p.3，Station 2 示例）**：NWP 与 LMD 存在显著系统
  偏差且随季节漂移：2019-01 前 NWP 辐照持续高于 LMD，2019-01 至
  2019-04 又持续低于 LMD，2019-04 后重新接近；NWP 温度倾向高估、气
  压倾向低估；强光时辐照易高估、弱光时易低估。因此直接拿 NWP 做普
  通监督学习会在季节分布漂移时退化。
- **方法组成（CDG = Correction + Domain Generalization）**：
  - 主干网络：**Bi-LSTM**（双向 LSTM），encoder 用多层 MLP +
    BatchNorm + LeakyReLU（3.2 节 p.5）；对 LMD 与 NWP 做季节编码
    （seasonal encoding / decomposition）与波动编码（fluctuating
    encoding）；
  - **NWP 校正**：设计 NWP 一致性损失使 NWP 的局部波动与 LMD 一致，
    校正 NWP 系统误差；
  - **域泛化（多域训练）**：将训练集划分为 `N` 个域（**定稿 `N = 8`**，
    p.7 4.1 节）。3.1 节（p.5）写“除测试与验证集外，将训练集均匀划
    分为 `N` 个域”；4.2 节（p.8）还讨论了迁移策略对比：把训练集最
    后一个月作为 target domain、其余作为 source domain（以及
    `tune-1` 冻结输入与隐层只微调输出层、`tune-2..5` 等不同微调/迁
    移策略，对照 Table 4）。定稿域数 `N=8` 与 4.2 节特定目标月策略
    的精确对应需结合 Fig.7 图示理解。
  - **总损失（式 11，p.7）**：
    `loss = Σ_i α_i·loss_fc(i) + λ1·Σ_i α_i·loss_cor(i)`
    `     + λ2·Σ_i Σ_j β_{i,j}·loss_dm(i,j)`，
    三项依次为预测损失、NWP 校正损失与跨域分布匹配损失（`loss_dm`
    用 **CORAL 损失**——批内域协方差矩阵 `C_i, C_j` 差异度量，式 9）。
    跨域重要性初值 `β_{i,j} = sqrt(α_i·α_j)`，并按 **boosting 自适应
    更新（式 10）**：当第 `n+1` 轮两域分布距离 `d^{(n)}` 不小于上一
    轮时，乘以因子 `G = 1 + sigmoid(d^{(n)} − d^{(n-1)}) > 1` 放大其
    权重，否则保持不变；最后对 `β` 矩阵做全局归一化。训练在验证集
    上的预测损失（式 8）达到最小时停止（early stopping，正文未写
    固定 patience 轮数）。

## 4. 超参数搜索、训练配置与指标（4.1 节，p.7，已逐字核对）

- **网格搜索候选空间**：历史窗 `W ∈ {7, 14, 28}`；主干维度 `d ∈
  {16, 32, 64, 128}`；损失权重 `λ1, λ2 ∈ {0.1, 1, 10, 100, 1000}`；
  编码器深度 `L ∈ {1, 2, 3, 4}`（搜索用验证集）。
- **选定超参数**：`d = 64`，`W = 14`，`L = 2`；`λ1 = 10`，`λ2 = 100`；
  batch size **`B = 16`（每个域，per domain）**（N=8 个域合计每轮
  域批处理规模远大于 16，算力和显存消耗须按域数考虑）；学习率
  **0.00002（2×10⁻⁵）**。
- **硬件与重复次数**：**NVIDIA RTX 2080 Ti GPU**，PyTorch 实现；**
  每组实验独立运行 5 次，取 5 次指标的平均值**（作者摘要/前期综述
  提到 RTX 2080 Ti 已在此核实）。
- **评估指标（关键：容量标幺 + 全天 96 步！）**：
  - 先把功率按电站**额定容量 `y_c`（nominal capacity）归一化为标幺
    值**：`y_{i,t} = power_{i,t} / y_c`（原文明确写“To clearly show
    the relative forecasting error against the nominal capacity ...
    normalize the power generation as `y / y_c`”）；
  - 再在这组标幺值上计算式 (12)：
    - `MAE = (1/(n·T)) Σ_i Σ_t |y − ŷ|`（对容量标幺的 MAE）；
    - `RMSE = sqrt((1/(n·T)) Σ_i Σ_t (y − ŷ)²)`（对容量标幺的 RMSE）；
    - `R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)²`（R² 对标幺缩放不变）；
  - **`T = 96`（一天全部 96 个 15 min 步）**，没有过滤夜间！因此夜间
    真值≈0 且模型夜间预测也接近 0 的点占了一半左右分母，使整体
    RMSE 大幅低于“只算白天样本”的 RMSE。
- **时间切分（4.1 节）**：训练集 **`< 2019-04-01`**；验证集
  **`2019-04-01` 至 `2019-05-01`**（4 月整月）；测试集 **`>= /
  after 2019-05-01`**（2019-05-01 之后到数据末尾 2019-06-13，约
  1.4 个月，集中夏初单季节，且按 UTC/BJT 边界存在前述 8 h 疑点）。

## 5. 原文主要结果与参照模型（防误读指南）

- **对比基线阵容（p.7）**：Bi-LSTM 堆叠 LSTM、加罚损失 LSTM
  （C-LSTM）、CNN、传统 ML（Decision Tree、Linear Regression、KNN、
  RFR、AdaBoost、Gradient Boost、Bagging、Extra Tree），以及两篇光
  伏领域方法：
  - **SD-CL-LGBM**：多分辨率相似日/相似时刻选取 + 1D CNN-LSTM 与
    LightGBM 集成；
  - **ITDE-GAT**：用 ICEEMDAN 分解晴空与波动分量，再用 ITDE 和 GAT
    融合时空信息（这两篇领域模型表现好于传统 ML 但相对 CDG 优势不
    明显；它们本身也可作为领域方法文献线索，但未列入当前候选池）。
  - 另对照不同迁移微调策略（`supervised`、`tune-1`–`tune-5`、域适应
    CDA 等，Tables 3–4）。
- **误差数值量级与口径（Tables 3、5 抽取核对）**：CDG 在 6 个站的
  测试 MAE 多在 **0.05–0.06**、RMSE 多在 **0.09–0.11**、R² 多在
  **0.85–0.90**（例：Table 5 中 station 2 列 CDG 完整行 MAE **0.0537**、
  RMSE **0.0938**、R² **0.8814**；station 1 对应 CDG 行 MAE 0.0514、
  RMSE 0.0898、R² 0.9005——Table 5 跨行合并抽取列序易串，引用单站
  单值前务必打开 PDF 第 10–12 页原表目视核对列归属；稳妥引用区间
  即可）。
- **为什么不能拿 `RMSE = 0.0938` 与 `lgbm_full` 12.93% 直接比**：
  1. `0.0938` 是**标幺值（即 9.38% 容量）的全天 96 点 RMSE**，含夜间
     大量近零误差样本；若白天约 44 点、白天容量 RMSE 为 13%，则同样
     误差在 96 点全天平均后约降至 `13% × sqrt(44/96) ≈ 8.8%`——量级
     与 0.094 接近，完全不代表比白天 `nrmse_cap` 低 30%；
  2. 测试期仅 **2019 年 5–6 月一个多月**（非 87 折跨四季 317 目标日），
     且训练样本用了固定季节源域设计，季节难度与全季混合主表不同；
  3. 存在 **UTC 日 vs 北京时日的 8 小时日界差疑点**以及 `M=5/6` 历史
     功率输入歧义；原结果是 **5 次独立训练均值**。

## 6. 复现与迁移建议（明确结论）

- **不建议作为统一 87 折首批复现对象**：CDG 需要多域划分、CORAL 域
  协方差损失、动态 boosting 域重要性 `β`、NWP 校正损失、Bi-LSTM 主
  干以及 5 次独立运行平均，代码量与调参敏感环节多，且无官方代码。
  它的最佳用途是：
  1. **文献原设置参考列**（如未来专设“PVOD 原论文切分参考表”，严
     格按其 `<2019-04-01` / 4 月验证 / `>=2019-05-01` 测试与容量标
     幺 T=96 口径另立小表，明确标注含夜间与日界时区疑点，**不与主
     表 12.93% 混比**）；
  2. **NWP 系统误差修正的思想借鉴**：如 LMD 与 NWP 辐照偏差随季节
     反转、强光易高估弱光易低估（p.3 图 3–4 观察），可作为解释
     `lgbm_full` 里 `cs_index` 特征作用的旁证（但只作解释，不把文
     献数字当我方实测结论）。
