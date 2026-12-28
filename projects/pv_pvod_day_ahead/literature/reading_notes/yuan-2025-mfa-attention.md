# Yuan et al. (2025) — MFA-attention（偏超短期多步预测，备选精简卡片）

- **身份**：Yuan, L. et al. (2025). *Multistep photovoltaic power
  forecasting based on multi-timescale fluctuation aggregation
  attention mechanism and contrastive learning*. International Journal
  of Electrical Power & Energy Systems, **164** (2025), 110389. DOI
  `10.1016/j.ijepes.2024.110389`（本地 PDF 17 页；PDF p.8 页脚对应期
  刊页 7/8 附近，期刊卷期页码以表头 `164 (2025) 110389` 为准，本笔记
  `p.X` 统一用 PDF 页序）。
- **官方代码**：正文与可用性声明未检出作者模型 GitHub/代码链接。
- **摘抄方法**：`paper_digest.py --profile deep` 证据包 + `find` 核对
  五档预测步长、Table 3 超参、训练轮数/重复次数与第 4.6 节局限。
- **项目角色**：SOTA **备选**。其主打的 **4-hour lead time（4 小时
  超短期）**多步场景更接近**超短期（ultra-short-term）**预测，按
  项目“风光/超短期与日前各自独立协议不混表”原则，**不应混入日前
  主对比表**；即便看它的 96 步（24 h）档，输入窗口与相似日检索也
  存在日前截点适配约束。

## 1. 数据集、变量筛选与切分（3.1 节，p.6–7）

- **两个数据集**：
  - **Trina**：澳大利亚 **DKASC（Desert Knowledge Australia Solar
    Centre，Alice Springs）** 的 Trina 光伏阵列（2009 年安装，容量
    **10.5 kW** 小型屋顶阵列），原始 **5 min** 采样，重采样到
    **15 min（每日 96 步）**；每日样本含 **11 个特征**（Table 1 列
    Active Power、Current Phase Average、Rainfall 等 DKASC 特有观
    测量）；
  - **Station01**：PVOD 中的 **`station01`**（河北 10 站之一，作者
    因数据长度与完整性选它做主测试集），记录时间写 **2018-07-01 至
    2019-06-12**（比 PVOD 官方截止 06-13 少写一天），15 min 分辨率。
    表中其功率均值量级为 MW（Table 1 标 Mean 3.68 MW 等）。
- **NWP 描述与原文小笔误（p.6）**：作者写 WRF 模型由
  **`ECMWF ERA5`** 大尺度预报驱动、4 km 网格、15 min 分辨率、提取
  **28–54 h** horizon 的 NWP 变量。这里把 PVOD WRF 初值写成
  **ERA5（再分析）**，而 PVOD 官方 Supplementary Note 2 明确是
  **ECMWF 业务预报 12 UTC 初值**（ERA5 是事后再分析，不能直接作实
  时起报初值）——属于作者对 WRF 驱动源的粗略表述/笔误，实际数据
  列就是 PVOD 自带的 `nwp_*` 列（lead 28–54 h）。
- **输入变量筛选（p.6–7）**：Station01 输入选取 **7 个与目标相关
  性 > 0.5 的变量（correlation > 0.5）**（具体清单在 Fig.6 与
  Table 2，相关性阈值筛选若在全数据集含测试期上算 Pearson 相关系
  数再挑特征，会有特征选择泄漏——我方若做相关筛选只能在训练折内
  做）；相似日检索使用**历史实测与 NWP 共有的变量**（common
  variables，4.2 节指出相似日质量主要由 **NWP 的 GHI 和 DNI** 驱动，
  p.10）。
- **预处理与切分（p.6–7）**：
  - **线性插值填补缺测值**并剔除极端异常值（全序列离线插值同样
    有跨 cutoff 邻点信息隐患，业务实现只能对历史输入在 cutoff 前
    处理或严格用因果插值，测试标签不填补）；
  - 数据集划分比例为 **7:2:1**，原文句子写
    `divided into training, test, and validation sets in a 7:2:1
    ratio` —— **名词顺序是 training, test, validation（train:test:val
    = 7:2:1）**，跟常规 train:val:test 不同，复现前必须核代码确认
    到底是 20% 测试还是 20% 验证；
  - 全数据做 **Z-score 标准化**，未在该句明确声明均值 μ 与标准差
    σ 只用训练集拟合（若全表 fit 有分布泄漏风险）。

## 2. 方法核心与输入窗口（第 2 节 p.3–6、Table 3 p.8）

- **整体流程三步**（Fig.5，p.5–6）：(1) 数据收集与预处理；(2) **
  基于对比学习的相似日选择（similar day selection via contrastive
  learning，用 TS2Vec 模型训练学习序列表示）**；(3) 预测模型实验。
- **TS2Vec 相似日检索（2.2 节，p.4 与 Appendix B p.16）**：用
  **TS2Vec**（时间序列对比学习表征框架）训练提取子序列上下文表
  征，通过重叠片段（overlapped segments）的对比损失学习上下文一
  致性而非绝对位置，池化得到序列表示后用向量相似度挑选**相似日
  序列**作为辅助输入；相似日选择与 NWP 输入结合（4.2 节强调模型
  内 GHI、DNI 是主要影响精度的变量）。
- **MFA-attention 模型结构（2.3–2.4 节，p.5–6）**：
  - **多尺度波动聚合（Multiscale fluctuate aggregation，MFA）**：
    通过多尺度相关/傅里叶频域相关函数 `S_corr(f)` 积分（式 3–4 含
    复指数 `e^{i2πft}` 频域表达）聚合不同时间尺度的功率波动特征；
  - **MFA-attention 编解码块（Fig.4，式 8–13）**：对历史序列
    `X_{t-L+1:t} ∈ R^{L×d}` 用 `SeriesDecomp` 分解为**季节项
    （seasonal）与趋势项（trend）**，编码器输入历史数据（文中写
    输入前一天历史序列），解码器分别接收季节与趋势两部分并通过
    线性填充均值连接（`L/2 + h` 长度拼接）做自注意力预测。
  - 它与 Autoformer 的季节-趋势分解 Encoder-Decoder 思路有亲缘性，
    但替换/增强了多尺度波动聚合注意力模块。

## 3. 超参数、训练与指标（Table 3 p.8、4.1/4.3 节 p.8/11）

- **固定超参（Table 3，p.8）**：
  - 输入序列长度 **`Seq Len = 96`**（24 h 历史）；
  - `Batch size = 32`；`Number of heads = 8`；`Dropout rate` 为
    **0.1**（部分对比模型 0.05）；Proposed（MFA）的 `Number of
    hidden nodes = 512`（对照 CNN/LSTM 64、CNN-LSTM 128、MLP 256、
    Autoformer/Informer/Transformer 512）；
  - MFA 消融附加模块的参数写为 **`(epochs = 5, heads = 8, dim = 64)`**
    （p.11 4.3 节：在基线模型上加 MFA 模块验证增益，dim=64 用于附
    加注意力层消融，主模型 Table 3 的 hidden nodes=512 别混淆）。
- **预测步长五档（4.1 节，p.8）**：**16 步（4 h）、32 步（8 h）、
  48 步（12 h）、64 步（16 h）、96 步（24 h）**。作者专门强调在
  **4-hour lead time（4 小时超短期）** 下 CNN/RNN 已表现不错，随
  着步长增加传统模型误差累积，MFA 在 **32–96 步**长序列上维持低
  误差优势。
- **训练与重复**：**PyTorch（Python 3.8 + CUDA 11.1）+ NVIDIA
  GeForce RTX 3090 GPU**（DELL PowerEdge T640 工作站）；实验独立
  重复 **5 次取平均**（4.1、4.3 节）。
- **指标**：表中报告 **MSE、MAE 和 R²**（Table 4 为 Trina，Table 5
  为 Station01，每个表 5 组对应五档步长）。由于数据做了 Z-score
  标准化，MSE/MAE 是小数尺度值（非 MW 原值；用原表 MSE 与 R² 反推
  方差也不能直接当容量 RMSE 读）。

## 4. 作者自述局限与项目取舍

- **原文自述局限（4.6 Discussion，p.12；及 p.10 案例分析）**：
  - 短中期预测主要依赖历史数据模式推断未来，**当历史数据不足或
    极端天气频繁出现时，仅靠相似日信息难以应对发电功率的突变**，
    导致精度下降；
  - 在部分中间步长（如 **32 步**预测曲线）中，模型预测中段误差
    明显偏大，说明 **MFA-attention 对全局信息的关注仍偏弱**（p.10
    作者原话解释）。
- **保留备选、暂不进入日前复现的理由**：
  1. **主打场景是 4 h lead 超短期多步预测**，`Seq Len=96`（过去
     24 h）连续滑窗滚动预测未来 4–24 h——直接套到 `D−1` 08:00
     固定日前截点，对午后目标点会用到 `D−1` 08:00 之后才观测到
     的历史序列（超短期滚动与日前一次性预测的本质区别）；
  2. 用 **TS2Vec 对比学习预训练 + 相似日检索**增加了一个外部预
     训练编码器与样本检索管线，训练与泄漏审计复杂度高于直接回
     归模型，且**无官方代码**；
  3. 输入含相关筛选后的历史实测序列、`7:2:1` 名词顺序歧义与离线
     线性插值。
  - 结论：归档备查即可；若未来仓库另立 `ultra_short_term`（超短
    期 4 h 前瞻）独立案例且只需一个无码方法参照时，再回来评估它
    （届时优先用本笔记已记清的五档步长与输入规格，无需重读全文）。
