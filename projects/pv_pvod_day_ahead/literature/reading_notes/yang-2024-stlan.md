# Yang et al. (2024) — STLAN（站点数据冲突暂缓，存档摘抄）

- **身份**：Yang, J. et al. (2024). *Day-Ahead PV Power Forecasting Model
  Based on Fine-Grained Temporal Attention and Cloud-Coverage Spatial
  Attention*. IEEE Transactions on Sustainable Energy, **15(2)**, April
  2024（本地 PDF 12 页；PDF p.3 对应期刊页 **1064**，即 PDF p.1 = 期刊
  p.1062，期刊页 = PDF 页 + 1061）。DOI `10.1109/TSTE.2023.3326887`（由
  `paper_digest.py` 首页自动提取）。
- **摘抄方法**：`paper_digest.py --profile deep` 证据包 +
  `paper_reader.py find` 核对原文“15 候选站/50 km/6 邻居站”与特征组
  成、参数设置段原文。
- **项目角色**：`hold_data_conflict`（因公开 PVOD 数据站数与邻居映射
  不成立，暂缓复现）。本笔记记录冲突铁证与原始口径，**防止以后重复
  检索重读全文**。

## 1. 数据与站点冲突铁证（II.A Dataset，PDF p.2–3 / 期刊 p.1063–1064）

- **时间范围（p.2 末–p.3）**：数据收集自 **2018 年 7 月至 2019 年 4
  月**，15 min 采样间隔（**不是完整到 2019-06-13 的 PVOD v5 时段**）。
- **日间截取方式**：去夜间后的日间范围固定为 **5:00–19:45**
  （`the daily time range is 5:00–19:45 after removing the night data`，
  p.3）；作者按“白天 15 h”定义日序列长度 `DL = 60`（参数节 p.7），
  对应约 60 个 15 min 点，而非按太阳天顶角动态筛选白天点。
- **站点冲突原文（p.3，逐字核实）**：
  - “Among the **15 alternative power plants** in the dataset, according
    to the approximate speed of cloud movement, **6 PV plants within
    50 km** of the target site were selected for analysis.”
  - **同一页紧接着又写**：“TARGET is the target prediction site and
    **the remaining six sites are neighboring sites**”（若 6 PV plants
    含 TARGET 则邻居应为 5，若“剩余 6 个邻居”则合计 1+6=7 站；而参数
    节 p.7 写 `Neighbor = 6`）。原文自身在“选 6 个站”还是“目标站外加
    6 个邻居共 7 个站”上就存在文字歧义。
  - 公开 PVOD v5 只有 **10 个站**，不存在 **15 个候选站池**；目标站
    位置（Fig.1 地理分布图）也未给出可直接对应的站号，且各站周边
    50 km 内能否凑齐 6 个（或 5 个）邻居站无法在不硬指定映射的情况
    下验证。**数据映射不成立**，这是维持 `hold_data_conflict` 的核
    心事实依据。
- **目标站装机**：作者写目标站装机约 **20000 kW（20 MW）**（p.3），
  PVOD 中 20 MW 站有 6 个，单凭 20 MW 不能锁定目标站。

## 2. 输入特征、窗口与归一化（IV.A，PDF p.6–7 / 期刊 p.1067–1068）

- **四组输入特征（p.6–7 原句完整核对）**：
  1. 目标站**过去 7 天的辐照数据**（previous seven-day irradiance）；
  2. 目标站**过去 7 天的功率输出数据**（previous seven-day output
     data —— **显式使用历史实测功率输入**）；
  3. **次日的 NWP 数据**（NWP data of the next day）；
  4. **6 个邻居站最近一天的辐照数据**（last-day irradiance data of
     the six neighbor sites——邻居站只用最近 1 天辐照序列）。
- **时间轴记号（III.A 问题定义，p.4–5）**：历史时间轴 `Tm =
  {t_c − DL·MD + 1, ..., t_c}`（`MD=7` 天，共 `Tm = 420` 个时刻），最
  后一天 `Tl = {t_c − DL + 1, ..., t_c}`，预测时间轴写为
  `Tf = {t_c, t_c+1, ..., t_c+DL−1}`——**历史末端与预测起点都写了
  `t_c`**，符号边界有 1 点重叠，实际索引实现必须确保输入索引严格
  早于目标索引以防单步错位。
- **参数设置（IV.C，p.7，逐条核对）**：
  - 日序列长度 `DL = 60`（15 h × 4 个 15 min）；历史天数 `MD = 7`
    （`Tm = 420, Tl = 60, Tf = 60`）；
  - 邻居站数 `Neighbor = 6`；相似序列注意力日内划分时段数 `TP = 6`；
  - Encoder 细粒度时间注意力保留最相似序列数 `U = 4`，其余相似序
    列注意力处 `U = 3`；并行注意力头数 `h = 8`；
  - 优化器 **Adam**、损失函数 **MSE**、初始学习率 **λ = 0.001**、
    batch size **16**。
- **归一化（式 9）**：Min-Max 映射到 `[0,1]`：`X' = (X − Xmin)/(Xmax
  − Xmin)`；正文只写公式，未明确声明 `Xmin, Xmax` 仅用训练集拟合
  （若按全表 min/max 归一化会引入测试集分布信息）。

## 3. 模型方法、切分与评价（第 III、IV、V 节）

- **方法**：STLAN（Spatial-Temporal Local Attention Network），基
  于 **Encoder–Decoder（Transformer 式）结构**；核心模块：
  - **细粒度时间注意力（fine-grained temporal attention）**：基于
    “相似日/相似序列”思想，动态计算注意力分数以检索预测时段最相
    似的历史功率序列片段；
  - **云量空间注意力（cloud-coverage spatial attention）**：自动捕
    捉 6 个邻近站中与目标站相匹配的功率序列（针对云团移动空间相关）；
  - **相似序列注意力分数（Similar Sequence Attention Score，式
    7–8）**：在局部序列匹配结果上做缩放点积注意力
    `AS(Q,K̄,V̄) = Softmax(QK̄^T/√d_K̄)V̄` 及多头拼接线性变换，端到端
    联合优化（不需要人工相似日特征工程）。
- **切分（IV.A，p.6）**：文字写 `ratio of 8:3`；但给出的具体日期却
  是训练集 **2018 年 7 月–2019 年 1 月（7 个月）**、测试集 **2019 年
  2 月–2019 年 4 月（3 个月）**——7:3 与 8:3 比例文字本身也不严格
  一致（7 个月约 212 天、3 个月约 89 天，比值约 70.4%:29.6%）。切
  分为前后时间段（训练在前、测试在后，不是随机打散）。
- **评价指标（IV.B，式 10–11）**：只用 **MAE** 与 **RMSE**（按常规
  样本均值公式定义，未在式 10–11 处写容量或均值归一化除式；测试
  样本白天为上述固定时段）。作者还按天气类型把测试日分成
  **sunny（晴天）/ non-sunny（非晴天）** 分组讨论（p.8）。
- **对比与消融要点（p.7–10）**：对比 ARIMA、LSTM、ConvLSTM 等基线
  （作者指出 LSTM 优于 ARIMA，ConvLSTM 抽取时空方式不同）；Table
  VIII 等消融把输入全部换成 NWP 数据作对比，结果显示保留多源时空
  历史特征比仅换成长序列 NWP 输入更稳（原文讨论 NWP 误差与长序列
  NWP 预报误差相当，p.8），也说明其模型**重度依赖多站历史功率/辐照
  相似序列**。
- **原文报告性能**：摘要报告其 RMSE **相比基线模型平均降低
  21.34%**（p.1 Abstract）；具体 MAE/RMSE 表格在 PDF Tables（多为
  多列模型对比，本摘抄未逐项搬运小数，因该模型已 `hold_data_conflict`
  不在当前复现队列；若日后核查性能表可用 `paper_reader.py find` 搜
  `Table I`–`Table X` 回原文定位）。
- **代码与可用性**：正文未检出官方模型 GitHub 链接。

## 4. 结论（为什么不复现）

- **保持 `hold_data_conflict` 不变**，理由三条充分且互相独立：
  1. 公开 PVOD v5 是 **10 站**，原文需要 **15 候选站池 + 50 km 内
     邻居站（原文还混写 6 站/剩 6 邻居）**，且目标站编号未公开，站
     点映射无法建立；
  2. 白天固定按 **5:00–19:45（DL=60）** 截取，与我方 `cosz >
     cos(85°)` 的 105,083 白天样本框不一致；
  3. 模型核心依赖**目标站过去 7 天功率序列 + 多邻居站序列**的空间
     相似注意力，即便硬凑 6 个邻居站，也已变成另一套空间配置下的
     自定义模型，不再是原文方法复现。全文 PDF 归档保留作多站空间
     注意力文献背景即可，不再重复投入检索。
