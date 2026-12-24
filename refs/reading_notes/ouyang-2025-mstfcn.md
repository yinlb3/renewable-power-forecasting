# Ouyang et al. (2025) — MSTFCN（PVOD 领域深度候选摘抄）

- **身份**：Ouyang, Z. et al. (2025). *Day-ahead photovoltaic power
  forecasting with multi-source temporal-feature convolutional networks*.
  Energy Informatics, 8:68. DOI `10.1186/s42162-025-00531-7`（开放获取
  OA；本地 PDF 17 页，`p.X` 即 PDF 页码，与页脚 `Page X of 17` 一致）。
- **官方代码**：GitHub 检索与 Data availability（p.16）均只给出 PVOD
  数据链接 `https://github.com/yaotc/PVODataset`，**未找到作者模型开
  源代码**；复现需按全文纯 PyTorch 自写。
- **摘抄方法**：`paper_digest.py --profile deep` 证据包 + `read --page
  9-10` 直接核对式 (17)–(21) 指标定义、训练策略、Other details 与滑
  窗输入定义。
- **项目角色**：`field_baseline_candidate`（无官方代码的深度领域候选，
  纯 CNN 时序卷积结构、复杂度中等）。**输入含历史 24 h LMD（不含历史
  功率作输入特征？见第 2 节核实）**，原设定非我方 87 折框。

## 1. 数据集、站点与预处理口径（p.10 Datasets / Experimental setup）

- **数据**：公开 **PVOD**（10 站，2018-07-01 至 2019-06-13，15 min）。
  - NWP：PVOD 自带 **WRF ARW v3.9.1**，每日运行一次，初值来自
    **ECMWF** 全球预报，提取未来 **28–54 h** 共 **7 个 NWP 特征变量**；
  - LMD：与 NWP 同步的 **7 个实测气象变量**（LMD 7 变量，p.10）。
- **选用电站（p.10）**：只用 **Station01（`station01`）和 Station08
  （`station08`）**，两站装机容量均为 **20 MW**；作者选它们的理由是
  数据记录最完整：Station01 有 **33,408** 条有效记录，Station08 有
  **33,120** 条。作者指出 Station08 非平稳性更强、NWP GHI 与实测 GHI
  偏差更大，导致各模型在 Station08 误差更高（p.11）。

## 2. 输入窗口、切分与数据增强（关键纠正此前笔记！）

- **原始数据集（Original）输入/输出（p.10 Experimental setup 原文
  明确写出）**：
  - 输入特征 1：**过去 24 h 的 LMD**（时间步 `t−95` 至 `t`，15 min 分
    辨率，共 **96** 个历史时隙，**7 个 LMD 实测气象特征**）；
  - 输入特征 2：**未来 24 h 的 NWP**（时间步 `t+1` 至 `t+96`，共 **96**
    个时隙，7 个 NWP 特征）；
  - 输出标签：对应未来时段 **`t+1` 至 `t+96`** 的**实际 PV 功率**（
    **96 步功率序列**）。
  - 架构维度设定（p.6）：历史时间步长 `L` 与预测步长 `T` 设为相等
    （`L = T`），且 `F_lmd = F_fmd = F_nwp = F`（各输入特征维数设为相
    等以便对齐卷积）。**注意 Original 的历史输入特征写的是 LMD 气象
    本身，没有列“历史实测功率”作为独立输入通道**（LMD 在 PVOD 字段
    名里是地面观测气象，不含 power，power 是目标列；这一点与我方
    含历史 LMD 但无历史功率的设定接近，但仍用了历史实测气象 LMD，
    在 `D−1` 08:00 截点下必须确认 `t` 的定义）。
  - **业务泄漏风险**：原文写的是连续滑窗“过去 24 h（`t−95..t`）+ 未
    来 24 h（`t+1..t+96`）”。若 `t` 就是预测窗口紧前起点（连续滑窗
    预测紧接未来 24 h），则历史窗口 `[t−95, t]` 截止于 `t` 完全已观
    测；但若要报目标日 `D` 的 00:00–24:00 且业务时点为 `D−1` 08:00，
    则 `D` 日 00:00 比 `D−1` 08:00 晚 **16 h**，不能把历史窗口顺移
    到 `[D−1 00:00, D 00:00]`（那包含 `D−1` 白天尚未观测的 LMD），
    必须把 LMD 历史窗口**固定截在 `D−1` 08:00**（如取
    `[D−2 08:15, D−1 08:00]` 共 96 步）并显式对齐到 `D` 日未来 NWP。
- **数据划分比例与时间顺序（重要更正！）**：
  - p.4（Methods，数据增强节）明确原文：**“First, the dataset
    containing NWP data and PV power output is chronologically
    divided into non-overlapping training, validation, and test sets.”**
  - p.10–11（Experimental setup）：再次写 **7:1:2** 划分为训练、验
    证、测试集。
  - **结论更正**：此前 `screening_notes.md` 与综述里写 MSTFCN
    “7:1:2 未写是否按时间顺序”是**不准确的**——原文 p.4 明确写了
    **chronologically（按时间顺序）且 non-overlapping（互不重叠）**，
    只是没给具体的起止日期截点（建议后续更新 `screening_notes.md`
    或综述对应措辞时一并修正，本次不在未要求时擅改主报告）。
  - 归一化防泄漏（p.4–5 与 p.10–11）：NWP 特征在训练集上逐特征做
    **最大-最小归一化（Min-Max，式 1）**，并用训练集计算的 min/max
    去转换验证集和测试集（作者明写“To avoid data leakage, the
    validation and test sets are transformed using the maximum and
    minimum values calculated from the training set”）；训练/验证/测
    试统一按训练集拟合的 min-max 参数缩放。
- **复合数据增强 FMD（Methods p.4–6，Original vs Augmented）**：
  - 复合增强包含两条手段：
    1. **基于 XGBoost 的 NWP 特征重构**：用训练集归一化 NWP 特征矩阵
       训练 XGBoost 以对应 PV 功率序列为监督信号学习映射（p.4–5）；
    2. **基于余弦相似度的 LMD 样本筛选**（p.5–6）：筛选历史中与当前
       条件**余弦相似度最高的 25 个时刻**（top-25 moments，参数在
       p.10 Other details 给出）来重构增强样本（FMD）。
  - **Augmented 数据集的模型输入（p.10）**：在 Original 的两个输入
    （过去 24 h LMD + 未来 24 h NWP）之上，**额外增加一个未来 24 h
    的 FMD 输入特征序列（`t+1..t+96`）**。
  - **复现建议**：统一协议适配优先做 **Original 配置**（无 FMD 分支，
    输入过去 24 h LMD + 未来 24 h NWP → 未来 24 h 功率，结构最干净、
    额外学习器为零）；FMD 引入 XGBoost 二次建模与相似度筛选，若要实
    现必须单独作为含增强变体并核查其历史样本池严格 `< train_cut`。

## 3. 网络结构与超参数（Methods p.6–8、Implementation p.9–10）

- **MSTFCN 模块组成**：并行卷积模块（Parallel convolution module，
  各分支用独立 1D 卷积核提取多尺度局部时序特征，`k=3, s=1`；Other
  details p.10 明确**每个卷积分支的输出通道数为 32**）+ 通道注意力
  模块（Channel attention module）+ 级联压缩模块（Cascade
  compression module：通道维先 2:1 压缩，再用 `k=5, s=1, p=2` 的
  宽 1D 卷积压缩上下文维，p.7–8）+ **时序分割模块（Temporal
  segmentation module，时间分段数设为 6，p.10）**+ 输出层（Output
  layer，输出未来 `T` 步功率序列）。
- **训练超参（p.9 Training strategy，式 17）**：
  - 优化器 **Adam**，固定学习率 **0.001**，batch size **32**；
  - 损失函数 **Huber loss**（式 17，`δ = 1.0`：`|y−ŷ| <= δ` 用
    `0.5(y−ŷ)²`，否则 `δ|y−ŷ| − 0.5δ²`）；
  - **每个模型独立训练 10 次（不同随机初始化），最终结果取这 10
    次预测的平均**（ensemble average over 10 runs！计算预算是单次
    训练的 **10 倍**，且显著平滑随机误差）；
  - 最大 epoch 数 **100**；early stopping 阈值为验证损失连续 **20
    个 epoch** 不下降。
- **软硬件（p.10）**：PyTorch **2.5.1**、Python **3.9.21**；正文只写
  “same hardware environment”，**未给出 GPU 具体型号**。

## 4. 评价指标公式（p.9–10，式 18–21，已逐字核对）

- **MAE**（式 18）：`(1/T) Σ |ŷ_i − y_i|`；**RMSE**（式 19）：
  `sqrt((1/T) Σ (ŷ_i − y_i)²)`。
- **nRMSE（式 20）**：**`nRMSE = RMSE / ȳ`**，`ȳ = (1/T) Σ y_i` 是
  **实测真值均值 `mean(y)`**（不是装机容量！）——论文表格里
  `nRMSE` 写成小数（如 `0.379` 代表 **37.9%** 均值口径）。
- **ACC（式 21）**：
  `ACC = (1 − sqrt((1/T) Σ_{i=1}^T (ŷ_i − y_i)²) / Cap) × 100%`，
  其中 **`Cap` 是电站装机容量**（本文 20 MW），**`T = 96`**（原文注
  释：每日 15 min 分辨率下的总时隙数 96），并报告测试集所有完整日
  的 **Mean ACC（逐日先算 `1 − RMSE_day/Cap` 再对天数求平均）**。
  - 原文未在式 21 处写 `cosz` 白天过滤（`T=96` 是全天 96 个时隙，晚
    上 0 功率点计入分母，含夜间零误差会抬高 ACC）。
  - **口径实证（重要）**：Station01 Original 的 MSTFCN 整体 RMSE =
    1.699 MW，若用全池化 RMSE 除以 20 MW 得 8.50%，则 `100 − 8.50 =
    91.50%`；但论文报告的 **Mean ACC = 92.937%**。两者不相等的原因
    正是：**逐日算 `RMSE_day/Cap` 再平均 ≠ 用全测试期总 RMSE 再除
    容量**（逐日非线性平均加日内点数/夜间构成差异）。这为我方报告
    反复强调“白天日均 ACC 不等于 `100 − nrmse_cap_pct`”提供了领域
    论文里的直接实例佐证。

## 5. 原文主要结果（不能与我方 87 折单站白天 NRMSE 混比）

- **Original 数据集（Table 1 部分，p.11–12，单位 MW，nRMSE 为均值口径）**：
  - Station01（装机 20 MW）：
    - **MSTFCN**：MAE **0.848 MW**，RMSE **1.699 MW**，nRMSE
      **0.379（37.9%）**，Mean ACC **92.937%**（对比模型中最优）；
    - 次优 TCN：MAE 0.901，RMSE 1.785，nRMSE 0.398，ACC 92.206%（作者
      正文说 MSTFCN 平均日 ACC 比第二名 TCN 高 0.73%）；
    - SCINet RMSE 1.926 / nRMSE 0.430；CNN RMSE 2.030 / 0.453；LSTM
      2.060 / 0.460；SVR 1.944 / 0.434；RF 1.968 / 0.439；LR 2.063 /
      0.460。
  - Station08（装机 20 MW）：所有模型 nRMSE 在 **0.484–0.576**
    （均值口径 48.4%–57.6%，p.11），明显高于 Station01 的
    0.379–0.460；作者分析 LR 在 Station08 的 nRMSE 比 Station01 高
    23.04%，源于 Station08 非平稳性和 NWP 质量差异。
- **Augmented（含 FMD）结果（Table 2 与 p.11–12、p.15 结论）**：
  - Station01 MSTFCN：MAE **0.801 MW**、RMSE **1.648 MW**、nRMSE
    **0.368（36.8%）**、ACC **93.017%**（对比 LR/CNN/TCN 等有改善）；
  - Station08 MSTFCN：Augmented 表内 RMSE **1.678 MW**（MAE 0.852，
    nRMSE 0.469，ACC 92.588%）；结论（p.15）引用两站 RMSE 为 **1.648
    MW 与 1.678 MW**。正文 p.11 另有一处引用 Station08 MSTFCN RMSE
    1.731 MW 比 TCN 低 3.89%——1.731 MW 与 Original Station08 基线值
    对应，正文混引了不同设置行，正式引用以对应表格列值为准。
  - **量级换算参考（非原文结论）**：1.648 MW 若按 20 MW 装机折成全
    日容量 RMSE 约 8.24%，但那含全天 96 点滑窗评估、10 次训练均值
    集成和不同测试段（最后 20% 约 2 个多月，含春夏季节），**不能拿
    它与我方 87 折白天 `nrmse_cap` 12.93% 直接比**。
- **消融（Table 3 节选，Original Station01，p.15 附近）**：去掉时间
  分割模块（MSTFCN-TS）性能掉得最多（RMSE 从 1.699 升至 **2.068 MW**，
  nRMSE 0.462，ACC 90.550%）；去并行卷积（MSTFCN-PC）RMSE 1.727，
  去通道注意力（MSTFCN-CA）RMSE 1.875，去级联压缩（MSTFCN-CC）RMSE
  1.818。说明时序分段与特征融合是其主要增益来源。

## 6. 迁移到 PVOD `business_day_ahead` 的可行性要点

- **结构与输入比 Cross-Unet 简单**：纯 1D 卷积 + 注意力 + 级联压缩，
  没有大 Transformer 解码器；Original 用 **96 步历史 LMD + 96 步未来
  NWP → 96 步功率**，与 PVOD 的 15 min 分辨率天然对齐。
- **必须做的业务适配**：
  1. 历史 LMD 窗口必须固定截在业务时点 **`D−1` 08:00 BJT 之前**
     （如 `[D−2 08:15, D−1 08:00]` 的 96 步 LMD），未来 NWP 支路取
     `D` 日 00:00–24:00 的 96 步 PVOD WRF 预报，目标输出为 `D` 日 96
     步功率并按 `cosz > cos85°` 取白天点进入 105,083 样本框；**不能**
     用紧挨目标起点向前推 24 h 的 LMD（会越过 `D−1` 08:00 cutoff）。
  2. 归一化 min/max 只在各折 `valid_bjt < train_cut_bjt` 的训练数据
     上拟合（原文训练集拟合规则一致，天然满足），预测输出反归一化后
     按统一协议裁剪到 `[0, cap_mw]`。
  3. 训练预算与随机性：原文用 **10 次独立初始化取均值**、最多 100
     epochs（patience 20）。在 CPU 上若进统一 87 折必须先把单次训练
     预算（epoch 上限/早停 patience）实测 smoke 并写明是预算适配；
     3 或 5 seeds 与原文 10 runs 均值不一致时须明确标注；主协议若只
     做一次固定种子需如实说明与原文 10 次集成差异。
- **未来窗口对齐检查**：模型架构里 `L = T`（输入历史 96 步，预测未
  来 96 步），我们保留 `L = T = 96` 但把历史窗和目标窗之间留出 **16
  h 业务间隔**，只改变两个张量的时间戳索引而不改张量形状 `(B, 96, F)`
  ——**这样原模型网络代码一行都不用改，只改数据切片的起止时间**！
  这是它比 Cross-Unet 更适合迁移到统一业务截点的一个重要工程优点。
