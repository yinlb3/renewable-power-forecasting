# NWP 功率预测多步训练/推理策略补充粗读笔记（篇关摘专项）

> 补充阅读纪律（2026-12-29）：本笔记是为回答「训练 7d 推理 7d」与「训练最近 1d、推理分段出 7d」两种策略选型而做的**专项粗读**，**只读题名、关键词、公开 Highlights 与摘要（或公开摘要片段）**，**从未阅读全文**；检索过程中搜索引擎混入的正文段落/表格 PDF 片段一律**不采用、不摘录**。
>
> 数据来源渠道：Crossref 官方元数据接口（题录字段）、arXiv 官方 API（`summary` 摘要字段）、公开网页检索返回的摘要片段与出版社 Highlights。未触碰已熔断的 OpenAlex/S2 接口，未抓取 ScienceDirect 正文。文献仅作机制证据与策略选型参考，本研究保持问题驱动独立成文视角。

## 1. 多步预测策略分类与 Recursive 误差累积证据

### S1 Renewable Energy｜Wu Y, Wang J. A novel hybrid model based on artificial neural networks for solar radiation prediction[J]. Renewable Energy, 2016, 89: 268-284. DOI: 10.1016/j.renene.2015.11.070

- **期刊层级核查**：*Renewable Energy*（中科院 1 区 Top / JCR Q1，SCI 1 区核心论据期刊，2025 年 JCR 学科排名前列；按本目录一贯核心口径记录，最终引用以单位认可分区表为准）。
- **关键词/主题（公开页面与 Highlights）**：solar radiation prediction；SOM-OPELM；多步预测策略对比（Recursive、DirRec、MISMO）。
- **公开 Highlights（原文记录）**：
  - “We propose the SOM-OPELM hybrid model for short term solar radiation prediction.”
  - “The proposed model with DirRec strategy or MISMO strategy outperforms the one with Recursive strategy.”
  - “The hybrid model outperforms than the BP model and ARIMA model.”
- **核心机制（仅据 Highlights 归纳）**：在太阳能辐射多步预测中，把预测按策略拆为递归型（Recursive，逐步把前步输出回传）、DirRec（直接多步/分方向）与多输入多输出（MISMO），公开 Highlights 明确给出 DirRec/MISMO 优于 Recursive 的结论。
- **机制借鉴与差异化启示**：用户提出的「思路二：1d 训练、推理依次跑 7 次出 7d」**只有在各次日块之间不回传上一段的预测功率（每次只喂入同一起报在该日块的真实 NWP）时，才属于直接分块推理（block-wise direct），而不是误差累积型的 Recursive**！如果第 2 次推理把第 1 次预测的功率拼回输入，就会落入文献中表现更差的递归回传陷阱。

### S2 IEEE Access｜Nelega R, Greu D I, Jecan E, Rednic V, Zamfirescu C. Prediction of Power Generation of a Photovoltaic Power Plant Based on Neural Networks[J]. IEEE Access, 2023, 11: 20713-20724. DOI: 10.1109/ACCESS.2023.3249484

- **期刊层级核查**：*IEEE Access*（SCI 收录期刊，非中科院 1 区/2 区核心论据定位，此处作多步策略对比方法参考；检索页编号 `10054046` 对应版本与期刊版同题录内容）。
- **摘要来源与完整度**：IEEE 公开检索页摘要片段（含方法与评估维度，末尾结论句在公开片段中截断，**未编造其胜负结论**）。
- **摘要要点（据片段如实摘录/归纳）**：
  - 研究对象为一座光伏电站（CETATEA photovoltaic power plant）5 年实测功率数据，采用 LSTM-RNN 预测光伏出力；
  - 明确比较两种策略：**递归策略（recursive strategy）**与**非递归多输入多输出策略（non-recursive Multiple-Input and Multiple-Output, MIMO）**；
  - 评估指标为 RMSE、MAE、MBE，系统改变**数据集规模、历史观测输入长度与预测时域长度**来观察各策略表现差异。
- **机制借鉴与差异化启示**：MIMO（一次成段多输出，对应「思路一：7d→7d 一一对应」的结构形态）与递归策略的优劣**依赖数据规模和预测时域**，不是哪种策略天然全胜——因此两种思路值得作为同一协议下的一对干净对照实验，而不是靠主观假设定终身。

### S3 Proc. Inst. Mech. Eng. Part A｜Hanifi S, Cammarano A, et al. Comparative analysis of strategies for multi-step ahead wind power forecasting for different forecast horizons and wind power datasets[J]. Proceedings of the Institution of Mechanical Engineers, Part A: Journal of Power and Energy, 2026, 240(2): 265-281. DOI: 10.1177/09576509251404793

- **期刊层级核查**：SAGE 旗下 SCI 收录期刊（非二区核心论据，作多步预测策略分类学参考；刊名按 Crossref 原刊名 `Proceedings of the Institution of Mechanical Engineers, Part A: Journal of Power and Energy` 记录）。
- **关键词（原文核实）**：Multi-step prediction；wind power forecasting；recursive strategy；direct strategy；multi-input multi-output (MIMO) strategy。
- **摘要要点（据 SAGE/NSTL 公开摘要片段如实记录）**：
  - 指出风能的随机性是并网功率预测的主要障碍，多步预测在风电管理与维护中关键；
  - 指出文献已提出多种多步策略，但缺乏系统对比来判断「数据中的离群值（outliers）如何影响不同预测时域下多步策略的精度」；
  - 将现有策略归纳为三类主路线：**recursive（递归）、direct（直接）与 MIMO（多输入多输出）**，并在不同预测时域和风数据集上比较（公开摘要片段在策略列举后截断，具体数值排名未在摘要片段中给出，不臆造）。
- **机制借鉴与差异化启示**：领域标准术语体系正是 **recursive / direct / MIMO** 三分。用户说的思路一属于典型的 **MIMO（7d→7d）**，思路二（1d 训练、推理 7 个日块分别直接输出且不回传功率）属于 **direct 多步策略的序列窗口实现**——成文 Related Work 用这套标准术语对齐读者，比自造名词更清楚，审稿人零解释成本。

## 2. NWP 融合策略与时域长短的关系

### S4 Solar Energy｜Chen D, Shi X, Jiang M, Zhu S, Zhang H, Zhang D, Chen Y, Yan J. Selecting effective NWP integration approaches for PV power forecasting with deep learning[J]. Solar Energy, 2025, 301: 113939. DOI: 10.1016/j.solener.2025.113939

- **期刊层级核查**：*Solar Energy*（中科院 2 区 / JCR Q1，符合本方案 SCI 二区及以上核心论据门槛；Crossref 题录核实 2025 年卷 301、文章号 113939，完整作者列表已核对）。
- **关键词（公开页面原文）**：Photovoltaic power；Forecasting；Numerical weather prediction；Time series forecasting。
- **公开 Highlights（原文记录）**：
  - “Five strategies are proposed for integrating NWP data into photovoltaic forecasting models.”
  - “Unified experiments on 14 models reveal horizon- and architecture-dependent benefits.”
  - “Guidelines support robust model selection for reliable PV forecasting.”
- **摘要要点（公开摘要片段，结尾截断处如实标注）**：
  - 提出并系统评估 5 种不同的 NWP 数据融合策略（记为 Method 1 至 Method 5）以提升光伏预测性能；
  - 在 **14 个代表性模型**和 **4 个预测时域（摘要原文记为 four forecasting horizons (4, 24, 72, and 144 steps)）** 上统一测试，覆盖短、中、长场景（注：单位原文写 steps，此处不擅自改写成小时）；
  - 公开摘要片段在 “Experimental results reveal that the effectiveness…” 处截断，后续具体排序未从正文获取（严格遵守不读正文纪律）。
- **机制借鉴与差异化启示**：核心 Highlights 硬结论——**NWP 融合方式带来的收益是「随时域长短而变、且随模型结构而变」的（horizon- and architecture-dependent）**。这直接支撑两点：① 思路二用短 lead 训练外推到长 lead 时，NWP 的利用效率会随时域变化，需要把 lead 或日块序号作为显式条件信息、并观察长提前量段表现；② 思路一 vs 思路二谁更优本身就可能与模型结构（A/B/C 不同路线）有关，值得在同一骨架下实证对比。

### S5 arXiv 预印本｜Mayer M J, Baran Á, Lerch S, Horat N, et al. Post-processing of ensemble photovoltaic power forecasts with distributional and quantile regression methods[EB/OL]. arXiv:2508.15508 (2025-08-21). URL: https://arxiv.org/abs/2508.15508

- **文献层级核查**：**arXiv 预印本（非 SCI 期刊正式卷期题录，此处按 arXiv 题录记录，不冒称 SCI 分区）**；作者 Mayer 等为本领域功率曲线/物理链方向活跃学者（本仓库已有其 2021 *Applied Energy* 物理链精读笔记）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 光伏功率预测常通过模型链（model chain）把 NWP 气象预报变量转换为功率预测，NWP 集合预报产生概率集合输入；
  - NWP 预报常带有**系统性误差，并沿模型链传播（propagate through the model chain）**，导致功率预测出现偏差或未校准；
  - 在匈牙利 7 个大型光伏站的短期集合预报上系统比较 7 种后处理方法，统计后处理相对原始集合预报均能显著改善表现，非参数方法优于参数方法，先进非线性分位数回归效果最佳。
- **机制借鉴与差异化启示**：NWP 误差会顺着映射链传播，而不同提前量的 NWP 误差分布不同（远端云量偏差更大）。思路二只用最近 1d 训练，第 2–7 天的误差特性会与训练段不同——因此离线评估按 lead 分段报告误差十分必要，能直接看见 7 次推理中第几次开始出现偏差放大。

### S6 arXiv 预印本｜Aupke P, Hassan M, Ali K, Seema S, et al. Physics-Informed State Space Models for Day-Ahead Photovoltaic Power Forecasting[EB/OL]. arXiv:2610.14014 (2026-09-29). URL: https://arxiv.org/abs/2610.14014

- **文献层级核查**：**arXiv 预印本（非 SCI 期刊正式题录，作方法机制参考）**。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 日前光伏预测需同时满足时间建模能力与物理转换约束，纯数据驱动模型容易忽略物理过程、产出超出运行范围的功率值；
  - 提出物理信息状态空间框架：将可微分的 PV 转换物理模型作为基线，再用选择性状态空间骨干（PowerMamba）从 NWP 输入学习 **24 小时预测时域（24-hour horizon）**上的残差修正；
  - 在一年公用事业级光伏数据上，相比纯物理基线 RMSE 降低 38.5%、MAE 降低 45.8%，且优于纯数据驱动模型；加入系统级物理约束带来最大幅度的性能增益，额外复杂改进边际收益有限。
- **机制借鉴与差异化启示**：在日块尺度上「物理基线/边界 + 学习残差」非常契合思路二的日块切片训练；思路二推理出 7d 时把每个日块的输出约束在 `[0, cap_mw]` 并参考该日晴空几何包络，能防止长提前量块出现非物理波动或超容出力（与我们 6.1 节输出截断与温和物理特征设计一致）。

## 3. 其他摘要参考（多分辨率组合思路，仅备选了解）

### S7 Electronics｜Moon J. A Multi-Step-Ahead Photovoltaic Power Forecasting Approach Using One-Dimensional Convolutional Neural Networks and Transformer[J]. Electronics, 2024, 13(11): 2007. DOI: 10.3390/electronics13112007

- **期刊层级核查**：MDPI *Electronics*（SCI 期刊，非二区核心论据，仅作多时间分辨率组合策略的摘要参考；Crossref 记录卷 13 期 11 文章号 2007）。
- **摘要来源与完整度**：Crossref 官方 `abstract` 字段完整摘要；作者字段按 Crossref 单条记录如实记为 `Jihoon Moon`（正式引用时建议再以期刊官网核对作者全表）。
- **摘要要点（完整摘要归纳）**：提出结合不同时间分辨率下**单步预测（single-step）与多步预测（multi-step）**的新多步光伏模型——用 1D CNN 做单步预测捕捉特定局部时间模式，再用 Transformer 基于 CNN 组合输出做多步预测以识别更长周期发电趋势；在 DKASC-ASA-1A 和 1B 数据集上验证能兼顾即时局部模式与长期趋势的预测。
- **机制借鉴与差异化启示**：说明「近端局部高精度学习 + 远端长程趋势建模」的组合思想在摘要层面也有对应探索。但按用户要求我们的实验主线只在思路一与思路二两条清晰逻辑里做，不额外发散第三种混合模型以免增加解释负担，本条仅作背景留档。

---

## 4. 共享跨提前量模型（样本 ×7）vs 分提前量独立模型（误差分布一致性）专项

> 本轮新增 7 条摘要级证据（S8–S14），专门回答用户指出的核心矛盾：**1 个共享模型按日块切片训练能享受训练样本 ×7，但 7 个提前量日的样本误差分布不一致**。纪律同前：只读题名、关键词、Crossref/arXiv 官方摘要字段与 Highlights，未读正文；检索中一处 arXiv 编号误配（`1911.03863` 实为 NLP 论文）经核对发现后已弃用，未写入笔记。

### S8 Energies｜Jayalakshmi N Y, Shankar R, Subramaniam U, et al. Novel Multi-Time Scale Deep Learning Algorithm for Solar Irradiance Forecasting[J]. Energies, 2021, 14(9): 2404. DOI: 10.3390/en14092404

- **期刊层级核查**：MDPI *Energies*（SCI 期刊，非二区核心论据，作为「多时域资源共享」机制直接对口参考文献；Crossref 题录核实卷 14 期 9 文章号 2404，共 8 位作者，首作者姓氏 Jayalakshmi）。
- **摘要来源与完整度**：Crossref 官方 `abstract` 字段完整摘要。
- **摘要要点（完整摘要原文核心句直引）**：
  - 文中明确指出单时域专用模型的两难：“**However, the single time scale model can perform better for that specific time scale but cannot be employed for other time scale forecasting. Moreover, the data consideration for single time scale forecasting is limited.**”（单时域模型在其特定时域可表现更好但不能用于其他时域，且用于单时域预测的数据利用有限）；
  - 为此提出基于**多任务学习算法（multi-task learning）的太阳能辐照多时域模型**，在任务间设计有效的**资源共享方案（resource sharing scheme between each task）**，底层采用 LSTM（并用 CSO 与 GWO 混合群智能算法做超参优化）；
  - 结果表述：“The proposed strategy demonstrated **highly consistent performance for all time scale forecasting** with improved metric results.”（在所有时间尺度上表现出高度一致的预测性能与指标改进）。
- **机制借鉴与差异化启示**：这篇摘要**几乎就是用户提出的「样本 ×7 vs 误差分布不一致」权衡的领域原版表述**——单时域模型「专而数据少」，多时域共享模型「资源共享、数据利用充分」。它给出的解法是**多任务学习 + 任务间资源共享方案**（而不是简单把所有任务硬塞进同一个无差别线性层），支持「共享主干 + 按提前量分组输出/资源分配」的结构折中。

### S9 arXiv 预印本｜Mishra S, Palanisamy P. An Integrated Multi-Time-Scale Modeling for Solar Irradiance Forecasting Using Deep Learning[EB/OL]. arXiv:1905.02616 (2019-05-07). URL: https://arxiv.org/abs/1905.02616

- **文献层级核查**：**arXiv 预印本**（经 Crossref 核查另有其他团队同名方向 *Energies* 2021 论文，但作者不同、非同篇，故本条按 arXiv 题录如实记录，不与 S8 混同）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 针对太阳辐照非平稳导致单点预测不足的问题，提出基于 RNN/LSTM 的**统一架构（unified architecture）**实现多时域（intra-hour 与 intra-day）端到端预测；
  - 在美国境内地理分散的多个站点做案例验证，强调可接入实时输入做多时域预测；
  - 摘要明确写明基准对比对象：“separate models for each time-scale during the day”（文献中为一天内各时间尺度**单独建模**的方法），报告统一架构的平均 RMSE 比表现最好的基于机器学习的多时域独立建模基准方法**降低了 71.5%**。
- **机制借鉴与差异化启示**：**支持用户「共享模型样本 ×7」一侧的直接实证摘要证据**——在太阳能辐照多时间尺度任务上，一个统一模型跨时域学习可以显著胜过「每个时域单独训练一套模型」。注意其单位为小时级时间尺度（intra-hour / intra-day），迁移到我们按日块/提前量分段做多天预测属于机制层面的借鉴而非同口径复现。

### S10 CVPR（CCF-A 顶会）｜Kendall A, Gal Y, Cipolla R. Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics[C]//CVPR. 2018. arXiv:1705.07115. URL: https://arxiv.org/abs/1705.07115

- **文献层级核查**：CVPR 2018 论文（**CCF-A 顶会、非 SCI 期刊**，按规则标注非 SCI，作多任务损失加权通用方法参考）；摘要通过 arXiv 官方 API 核实。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 多任务学习系统性能**强烈依赖于各任务损失之间的相对权重**，手工调这些权重既困难又昂贵；
  - 提出基于各任务**同方差不确定性（homoscedastic uncertainty）**来自动加权多个损失函数的通用原理，使不同量纲/不同尺度的回归与分类任务能被同时联合训练；
  - 摘要明确给出结论：“we show our model can **learn multi-task weightings and outperform separate models trained individually on each task**”（模型能自动学到多任务权重，且**优于在每个任务上单独训练的独立模型**）。
- **机制借鉴与差异化启示**：**正面回应用户「7 个天数样本误差分布不一致」这个缺点的经典通用方法**——不同提前量 lead 的预测误差方差（噪声水平）不一样，若直接等权 MSE 混合训练，方差大的远端样本梯度会主导参数更新。把 7 个日块看成 7 个相关回归任务，用**可学习的提前量不确定性对损失自动加权**，可以在保留共享主干（样本 ×7）的同时抑制高噪声 lead 样本的干扰，且文献报告其效果能优于各任务独立模型。

### S11 arXiv 预印本｜Wen R, Torkkola K, Narayanaswamy B, Madeka D. A Multi-Horizon Quantile Recurrent Forecaster[EB/OL]. arXiv:1711.11053 (2017-11-29). URL: https://arxiv.org/abs/1711.11053

- **文献层级核查**：**arXiv 预印本（未冒称 SCI 期刊卷期）**。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 提出通用概率多步时序回归框架（MQ-RNN），结合序列到序列网络（RNN/CNN）的时序表达力、分位数回归的非参数特性与**直接多视野预测的效率（efficiency of Direct Multi-Horizon Forecasting）**；
  - 设计专门的训练方案 **forking-sequences** 来提升序列网络训练的稳定性与性能；
  - 框架可同时容纳时间协变量与静态协变量、跨多个相关序列共同学习（learning across multiple related series），在电力价格与负荷公开概率预测竞赛及亚马逊需求数据上验证。
- **机制借鉴与差异化启示**：说明「直接多视野输出（不递归）」与「跨序列共享训练」并不冲突，且训练稳定性依赖专门样本构造方案（forking-sequences）。对我们而言，切日块样本训练共享模型本身就是一种更简单的稳定训练方案，推理时按起报铺出 7d 输出也避免了逐步递归。

### S12 Energies｜Kim E J, Jeon Y H, Park Y C, Park S S, Oh S J. Evaluation of Photovoltaic Generation Forecasting Using Model Output Statistics and Machine Learning[J]. Energies, 2026, 19(2): 486. DOI: 10.3390/en19020486

- **期刊层级核查**：MDPI *Energies*（SCI 期刊，非二区核心论据，作 NWP 输入误差提前量特征参考；Crossref 核实完整 5 位作者题录，卷 19 期 2 文章号 486）。
- **摘要来源与完整度**：Crossref 官方 `abstract` 字段完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 通过改善 NWP 输入质量（用 MOS 方法订正 UM-LDAPS 的温度、风速、太阳辐射系统误差）来提升光伏功率预测，随机森林作为功率预测模型；
  - MOS 将温度、风速、太阳辐射的 NWP RMSE 降低 **38.1%–62.3%**；相应地光伏功率预测误差在 **1–6 h、7–12 h、19–24 h 三个提前量区间**降低 **70.0%–78.7%**，校正后各提前量区间 nMAPE 稳定在约 **7%–8%**。
- **机制借鉴与差异化启示**：摘要按 **lead 区间（1–6h / 7–12h / 19–24h）分段报告与校正 NWP 误差**，直接印证了「不同提前量区间的误差结构不同、按提前量分段处理有效」。**边界区分（防与 PVOD 负收益撞车）**：PVOD 子项目已证明「事后对功率残差做 MOS 校正」是负收益（不采纳），而本条是「对 NWP 输入气象变量做校正」且按 lead 段分析——我们只借鉴其**按 lead 分段处理/特征缩放的思想（做成可配置的 lead 条件化输入）**，不在本模型里引入功率事后 MOS 校正环节。

### S13 IJCAI（CCF-A 顶会）｜Lim B, Arik S O, Loeff N, Pfister T. Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting[C]//IJCAI. 2019. arXiv:1912.09363. URL: https://arxiv.org/abs/1912.09363

- **文献层级核查**：IJCAI 2019（**CCF-A 顶会、非 SCI 期刊**，作多时域通用模型架构参考）；摘要经 arXiv 官方 API 核实。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 多时域预测问题通常混合三类输入：**静态协变量（static/time-invariant covariates，即我们的站点局地属性）**、**已知的未来输入（known future inputs，即未来 NWP）**和**仅历史可见的外生序列**；
  - TFT 用循环层处理局部关系、可解释自注意力学长程依赖，并通过**专门的特征选择与门控组件（feature selection and a series of gating layers to suppress unnecessary components）**来抑制不必要成分；
  - 在多个真实数据集上展示了相比现有基准的显著性能提升（未在摘要中给出逐 lead 单独模型的对照数字，不编造）。
- **机制借鉴与差异化启示**：**为多时域共享模型如何隔离异质性提供了结构参照**——静态站点信息、未来 NWP 和历史量应当分开编码并在融合前做门控筛选；同样地，提前量 lead 信息可作为门控条件参与特征筛选（如 FiLM 条件调制），让同一共享模型在不同 lead 下激活不同的有效特征通道。

### S14 The Journal of Engineering｜Zhao Y, Li D, Chen K, Wang W, Pan S. Joint Wind–Photovoltaic Power Forecasting Based on MultiTask Learning With Partial Site Observations[J]. The Journal of Engineering, 2026, 2026. DOI: 10.1049/tje2.70183

- **文献层级核查**：IET/Wiley *The Journal of Engineering*（SCI/工程综合期刊，非二区核心论据，作多任务架构比较参考；Crossref 核实 2026 年卷、作者 5 人）。注：检索中曾返回该文正文架构讨论片段，**按篇关摘纪律未采用**，本条只取 Crossref 摘要字段。
- **摘要来源与完整度**：Crossref 官方 `abstract` 字段完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 面向分布式风光场站历史测量数据不足问题，提出联合预测多站出力的多任务学习框架（配合 Kriging 与 MCP 补齐缺测站历史数据）；
  - 核心动机是**将多个预测任务聚合到一个多任务模型中，以提高建模效率并利用站点间相关性**；
  - 对比了 **3 种多任务联合预测架构**，实验结果显示**基于 LASSO 的多任务回归模型在这 3 种架构中精度最高**（而非全部 3 种都能同等受益）。
- **机制借鉴与差异化启示**：**支持「聚合任务提高样本/建模效率」的大方向，同时提醒共享架构的选择本身有讲究**——3 种多任务架构只有部分最优，盲目全共享不一定赢。因此我们把共享方式（纯共享头 vs 分 lead 头 vs lead 条件化）做成小矩阵实验对比，用真实数据决定共享程度，不主观拍死。

## 5. 补充：7d 上下文直接进模型 vs 分段共享权重的关系辨析（用户第五轮提问）

### S15 ICLR（CCF-A 顶会）｜Nie Y, Nguyen N H, Sinthong P, Kalagnanam J. A Time Series is Worth 64 Words: Long-term Forecasting with Transformers[C]//ICLR. 2023. arXiv:2211.14730. URL: https://arxiv.org/abs/2211.14730

- **文献层级核查**：ICLR 2023（**CCF-A 顶会、非 SCI 期刊**，作时序模型架构方法参考）；摘要经 arXiv 官方 API 核实，即 PatchTST 原典。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要核心原文记录）**：
  - 模型基于两个关键组件：“(i) **segmentation of time series into subseries-level patches** which are served as input tokens to Transformer; (ii) **channel-independence** where each channel contains a single univariate time series that **shares the same embedding and Transformer weights** across all the series.”（把时间序列切成子序列级 patch 作为 Transformer 输入 token；各通道共享同一嵌入与 Transformer 权重。）
  - Patching 设计的三重好处（原文直引）：“Patching design naturally has three-fold benefit: **local semantic information is retained** in the embedding; **computation and memory usage of the attention maps are quadratically reduced** given the same look-back window; and **the model can attend longer history**.”（局部语义保留在嵌入里；相同上下文窗口下注意力图计算与显存平方级下降；模型能关注更长上下文。）
- **机制借鉴与差异化启示**：**直接澄清「切 7 段进共享权重」和「直接 7d 进模型做全局注意力」并不是非此即彼的对立面**：
  1. **真正过时的/没必要的**是把 7 天切成 7 段后**各段独立跑完就各自出预测、段与段之间不做任何全局注意力交互**——段间天气过程关联被人为切断；
  2. **不过时、恰是主流的做法**是 PatchTST 式的「**共享权重的局部 patch 嵌入投影（分段共享权重）→ 全部 patch token 一起送入同一个 Transformer 做全局自注意力（直接 7d 上下文全局交互）**」。也就是说「共享局部嵌入压缩」与「全局 7d 注意力」是**前后衔接的两步**，共享投影负责把 672 个 15 min 点压成少量高语义 token（例如 patch=24 步即 6h 时只有 28 个 token，注意力矩阵极小、计算几乎免费），全局注意力负责在完整 7d 上下文上直接建模依赖。7d 上下文在现代模型里完全不长，用户「直接 7d 进模型注意力不难」的判断成立。
