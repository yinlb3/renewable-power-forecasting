# 2025–2026 时序基础模型（TSFM）与协变量前沿补充粗读笔记（篇关摘专项）

> 阅读纪律（2026-12-29）：本专题为响应「深度学习发展极快，近三年文献也会过时，多看看别定死」而做的最新前沿追踪粗读。**只读题名、关键词与官方摘要字段/公开 Highlights**（通过 arXiv 官方 API 的 `summary` 摘要、Crossref 元数据与出版社公开摘要页获取），**未阅读任何正文或 PDF**。检索结果若夹带正文 HTML/PDF 片段一律不采用。
>
> 题录层级说明：以下条目均按 arXiv 官方 API 返回的真实提交日期与版本记录题录（已核实到 2026 年 12 月当月预印本）。**未在 Crossref 或出版社官网单独核实正式期刊/会议卷期接收状态的，一律如实标注「arXiv 预印本」**，不凭印象冒称 SCI 分区或顶会录用；后续成文引用前若正式发表了期刊版，需再补核题录。

## 1. 电力领域专用时序基础模型（最关键的撞车预警与风向标）

### F1 arXiv 预印本｜Ge Y, Zhou Y, Guo Q, et al. VOLT: A Foundation Model for Universal Time-Series Forecasting of Power Systems[EB/OL]. arXiv:2612.10678v1 (2026-12-07). URL: https://arxiv.org/abs/2612.10678

- **题录与团队核查（极其重要）**：arXiv 官方 API 返回前 3 位作者为 **Yanshuo Ge（葛彦硕）、Yanzhen Zhou（周艳真）、Qinglai Guo（郭庆来）**——**正是本目录主文献（葛彦硕等《中国电力》2025 那篇协变量注意力 Time-LLM 论文）的核心作者团队**！提交日期 **2026-12-07**（距离今天仅约 3 周，arXiv API 真实记录）。提交月份与作者身份已核实；正式期刊/会议接收状态未另行核实，故按 arXiv 预印本题录记录。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 提出 **VOLT——面向电力系统通用时序预测的协变量感知基础模型（covariate-informed foundation model）**，支持负荷、光伏、风电的**零样本预测**，支持**可变的输入/输出长度（variable input/output lengths）、可变协变量数量与不同时间分辨率**；
  - 通过显式提取与目标相关的协变量信息融入预测过程，有效利用**未来气象协变量（future meteorological covariates）**，保持跨数据集泛化能力；
  - 结果（摘要数字原文）：相比第二好的时序基础模型，负荷、光伏、风电零样本 RMSE 分别降低 **32.6%、13.4%、7.53%**；在全样本与少样本设定下也优于代表性端到端监督模型；
  - 效率（摘要原文）：参数更少、推理显存与 FLOPs 低于现有协变量感知基础模型，**可在消费级 GPU（consumer-grade GPUs）上部署推理**。
- **对本项目的重大影响（防撞车第一预警）**：
  1. **主文献团队自己已经发生了范式升级**：2025 年他们还在发「协变量注意力 + Time-LLM（BERT 重编程）」，到 **2026 年 12 月**已转向专门的**电力协变量时序基础模型（TSFM）+ 零样本 + 可变输入输出长度 + 未来 NWP 驱动 + 消费级 GPU 推理**！这直接证明用户说的「近三年文献也会迅速过时」是千真万确的。
  2. 若我们还把成文定位在「改进葛彦硕 2025 模型的协变量注意力/切片方式」，等于用 2024 年的武器去打作者团队 2026 年底的新模型——**彻底印证了「问题驱动、独立成文、不绑定单篇论文」的正确性，同时警示我们的深度对比基线不能只停留在 2023 年的原版 PatchTST/Time-LLM 上**。
  3. VOLT 强调的可变输入输出长度与消费级 GPU 推理说明：**变长窗口支持已是 2026 新模型的标配能力**，我们推理按起报出 7d 的需求完全顺势，但不能单凭「支持 7d 输出」当新颖点。

### F2 arXiv 预印本｜Chen D, Shi X, Xu X, et al. Foundation-Style Pretraining for Scalable and Transferable Distributed PV Forecasting[EB/OL]. arXiv:2610.27763v1 (2026-10-20). URL: https://arxiv.org/abs/2610.27763

- **题录与团队核查**：arXiv API 记录前 3 位作者 **Dayin Chen、Xiaodan Shi、Xin Xu**——与本专题 S4（Chen et al., *Solar Energy* 2025 NWP 融合策略论文）的 Dayin Chen、Xiaodan Shi **同团队延续工作**（2026-10-20 提交）。正式发表状态未核实，按 arXiv 预印本记录。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 针对大量地理分散分布式光伏站「单站单时域建模导致新站接入与扩展需反复重训」的问题，提出**领域专用的基础模型式预训练框架（domain-specific foundation-style pretraining）**，从异构多站、多预测时域光伏数据中学习共享预测模型；
  - 将 **NWP 辅助预测形式化为序列补全问题（sequence-completion problem）**，统一历史光伏功率、气象观测、**未来 NWP 预报**和时间编码；系统比较三种预训练目标（forecast-aligned 重构、通用重构与混合重构），混合目标在精度、NWP 退化鲁棒性与下游适配间最均衡；
  - 在 **479 个分布式光伏站**上实验（**340 站用于模型开发、139 个空间上留出的站点用于零样本评估**），预测时域覆盖 **6 小时到 7 天（6 hours to 7 days）**；多站预训练模型优于单站与共享监督基线及通用时序基础模型，并可直接部署到新站、在本地数据积累后做区域适配。
- **对本项目的重大影响（直接撞车区提示）**：
  - 「**NWP 辅助 + 跨站共享预训练 + 6h 到 7d 多预测时域 + 未见站零样本泛化**」这一整套组合，在 **2026 年 10 月**已被该领域团队系统提出并大规模验证（479 站、139 站空间留出）！
  - 因此**「跨站共享 + 7d 上下文/7d 输出 + 多站点泛化」不能再作为我们论文的主打新颖点**（它正在迅速成为 2026 年的基线配置）。我们必须把差异化重心放在**别的机制上**（见本笔记末第 4 节与主方案 2.5 节的差异化重定位）。

## 2. 协变量感知通用时序基础模型（TSFM）与适配新范式

### F3 arXiv 预印本｜Ansari A F, Shchur O, Küken J, Auer A, et al. Chronos-2: From Univariate to Universal Forecasting[EB/OL]. arXiv:2510.15821v1 (2025-10-17). URL: https://arxiv.org/abs/2510.15821

- **题录层级**：Amazon Chronos 团队预印本（arXiv 官方 API 记录前 6 位作者已核实；正式发表卷期未单独核实，按 arXiv 题录记录）。另有 2026 年正式版 Chronos-2 期刊/会议版本见检索线索，引用前以核实后的正式题录为准。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - Chronos-2 支持**单变量、多变量与协变量感知的零样本预测**；核心采用**组注意力机制（group attention）**实现上下文内学习（ICL），使一组相关序列、一个多变量序列的各变量、或预测中的目标与协变量之间高效共享信息；
  - 通过在单变量序列上施加多样多变量结构的合成数据训练获得上述通用能力；
  - 在 fev-bench（侧重多变量与协变量预测）、GIFT-Eval、Chronos Benchmark II 三大基准上达到 SOTA；在含协变量的任务上以大幅优势胜过基线，能源与零售案例进一步体现实用性；可作为即插即用通用预测模型使用（"as is"）。
- **机制借鉴与差异化启示**：**协变量预测（包括未来 NWP）已经进入「预训练 TSFM 零样本 ICL 直接吃目标+协变量组注意力」的时代**。这意味着任何「把 NWP 塞进时序模型」的工作，2026 审稿人都可能拿 Chronos-2 这类零样本协变量 TSFM 问一句「你跟它不微调或轻量适配比怎么样？」。

### F4 arXiv 预印本｜Qin G, Chen Z, Liu Y, et al. CoRA: Covariate-Aware Adaptation of Time Series Foundation Models[EB/OL]. arXiv:2510.12681v1 (2025-10-14). URL: https://arxiv.org/abs/2510.12681

- **题录层级**：arXiv 预印本（2025-10-14 提交，Guo Qin、Zhi Chen、Yong Liu 等，正式发表状态未核实）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 针对 TSFM 多为单变量预训练、对多样外生协变量不敏感的问题，提出通用协变量适配框架 CoRA：保持基础模型主干冻结作为特征提取器（冻结特征表示被证明比原始数据更有信息），将协变量信息注入预测；
  - 技术上维持初始化等价与参数一致性：用 **Granger Causality Embedding（GCE）**自动评估协变量相对目标变量的因果可预测性权重，并采用**零初始化条件注入机制（zero-initialized condition-injection mechanism）**，**避免灾难性遗忘**并逐步融入外生信息；
  - 协变量支持**时间序列、语言（language）和图像**多种模态；在全样本或少样本训练下优于 SOTA 协变量感知深度预测器，协变量感知预测 MSE 降低 **31.1%**。
- **机制借鉴与差异化启示**：
  - **「冻结主干 + 零初始化条件注入 + 协变量因果权重筛选」正是 2025–2026 最前沿、最稳健的预训练模型适配范式**，而且明确支持**语言（文本）协变量**！这与我们路线 B/C「冻结 Qwen 主干、训练软提示/适配器」高度同构——我们可以把**零初始化门控/零初始化条件注入（保证训练第 0 步不被随机注入破坏）**吸收进我们的路线 B/C 设计中（通用思想、明确引用 CoRA 类方法），比单纯软提示更稳。

### F5 arXiv 预印本｜Han L, Liu Y, Li L, et al. UniCA: Unified Covariate Adaptation for Time Series Foundation Model[EB/OL]. arXiv:2506.22039v2 (2025-06-27, v1 2025-06). URL: https://arxiv.org/abs/2506.22039

- **题录层级**：arXiv 预印本（2025-06-27 版本 v2，作者 Lu Han、Yu Liu、Lan Li 等，代码开源声明见摘要；正式接收会议/期刊未单独核实，按 arXiv 记录）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - TSFM 主要针对实值时间序列预训练，难以处理**类别变量、多模态数据（图像、文本）**等异构协变量；提出统一协变量适配框架 UniCA；
  - 两步机制：先做**协变量同质化（covariate homogenization）**，把异构协变量转换成高层同质的序列表示，再通过统一的**基于注意力的融合机制**融合；既引入额外协变量信息，又保留 TSFM 原有泛化能力；
  - 在多个单模态与多模态协变量感知基准上验证优效性。
- **机制借鉴与差异化启示**：「异构协变量先各自映射到统一表示空间 → 注意力融合」是多模态协变量融合的主流思路。若我们把**数值 NWP 序列 token** 与**中文天气情景 LLM 嵌入 token** 统一投影到同一维度空间后做交叉注意力融合（而不是生硬拼接），结构上就与 UniCA 的融合逻辑一致，也更符合 Transformer 原生设计。

## 3. 电力系统 TSFM 基准、轻量插件、物理检索与跨变量状态空间新架构

### F6 arXiv 预印本｜Za'ter M E, Hodge B M. Empirical Assessment of Time-Series Foundation Models For Power System Forecasting Applications[EB/OL]. arXiv:2604.22077v1 (2026-04-23). URL: https://arxiv.org/abs/2604.22077

- **题录层级**：arXiv 预印本（2026-04-23 提交，作者 Muhy Eddin Za'ter 与 Bri-Mathias Hodge，两人姓名已核实）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 在 ERCOT 电网的高分辨率 **ARPA-E PERFORM 数据集**（太阳能、风电、负荷）上，系统对比时序基础模型、Transformer 架构与深度学习基线；
  - 评估 **8 项核心能力**：零样本表现、微调效率、多变量输入输出处理、**预测时域敏感性（horizon sensitivity）**、未见站点泛化、概率预测与**上下文窗口影响（context window effects）**；
  - 参评模型包括 **TimesFM、Chronos-Bolt、Moirai-L、MOMENT、Tiny Time Mixer、TFT、PatchTST、TimeXer、LSTM、CNN**；
  - 摘要说明研究目标是为「**何时时序基础模型能提升可再生能源与负荷预测，何时其他方法仍是电力运行更实际的选择**」提供清晰指导（**摘要未列出具体名次数字，故不臆造谁第一**）。
- **机制借鉴与差异化启示**：从研究问题设置就能看出 2026 年电力预测的共识——**时序基础模型并非在所有设定下天然优于其他深度方法，上下文窗口与预测时域敏感性都是核心变量**；做基线比较必须覆盖「经典深度基线（PatchTST/TimeXer 类）+ 现代 TSFM」两个梯队，单比一两款模型说服力不够。

### F7 arXiv 预印本｜Shang Y, Yao Z, Jin N, et al. LightGTS-Cov: Covariate-Enhanced Time Series Forecasting[EB/OL]. arXiv:2602.10412v1 (2026-02-11). URL: https://arxiv.org/abs/2602.10412

- **题录层级**：arXiv 预印本（2026-02-11 提交）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 针对 TSFM 常忽略外生协变量或只做简单拼接的问题，在约 **100 万参数（~1M-parameter）**的轻量周期感知骨干 LightGTS 上，只增加约 **0.1M 参数（~0.1M）的 MLP 插件**，通过残差方式修正解码输出以整合时间对齐的协变量（同时支持过去与未来已知协变量）；
  - 在电价与能源发电协变量基准上、无论是否提供未来已知协变量都优于原骨干与其他协变量基线；
  - 两个真实能源落地案例中明确包含 **利用未来气象预报做长期光伏功率预测（long-term photovoltaic power forecasting with future weather forecasts）**，部署后精度与稳定性良好。
- **机制借鉴与差异化启示**：「**轻量主干 + 极小参数（0.1M）残差协变量插件**」在真实光伏未来气象驱动场景有效且极省参数——呼应我们路线 A「LLM 只离线提特征，下游轻量预测模块单独训」的高效率逻辑：不一定非要把数值主干也做得很大。

### F8 arXiv 预印本｜Fan H, Liu W, Lu Y, et al. PARA-PV: Physics-Aware Retrieval-Augmented PV Prediction Based on Frozen Foundation Model and Distribution Shift Correction[EB/OL]. arXiv:2607.08079v1 (2026-07-09). URL: https://arxiv.org/abs/2607.08079

- **题录层级**：arXiv 预印本（2026-07-09 提交，代码链接公开于摘要）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 三步框架：① 多变量光伏观测编码为 patch 表示，通过物理感知检索检索在时序形状、功率水平、光伏运行状态与日内时段上一致的历史 patch/相似轨迹，给出物理接地的基础预测；② 用**冻结的 Chronos 时序基础模型先验 + 轻量残差适配器**校准基础预测，不覆盖物理接地结果；③ 针对天气与昼夜工况变化下的条件分布偏移，按功率、天气、时间戳与昼夜条件做**门控均值与尺度修正（gated mean-shift and scale corrections）**；
  - 损失函数将样本分为峰值、爬坡、夜间与常规工况并自适应重加权，防止占主导的常规工况压制关键状态学习。
- **机制借鉴与差异化启示**：**防撞车区分 + 设计借鉴并存**：它的 LLM/基础模型用法是「冻结 Chronos 数值先验 + 物理相似日检索 + 残差校准」，而我们是「中文天气情景文本 + Qwen 语言先验 + 数值 NWP 融合」，两者**注入的信息模态与机理不同**（文本情景语义 vs 相似日检索/数值先验）。它把样本按工况重加权的思路与多任务不确定性加权异曲同工，可参考为可选机制但不堆砌。

### F9 arXiv 预印本｜Longarini L, Rongoni A, Silenzi S, et al. Time series Foundation Models based on Physics-Informed Synthetic Histories for Cold-Start Photovoltaic Forecasting[EB/OL]. arXiv:2606.07457v1 (2026-06-05). URL: https://arxiv.org/abs/2606.07457

- **题录层级**：arXiv 预印本（2026-06-05 提交）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 解决光伏新站投运时无目标站历史观测的冷启动问题：利用**电站元数据（plant metadata）与气象协变量**生成物理合理的合成发电历史，让 TSFM 通过推理时条件化（in-context conditioning）进行零样本预测；
  - 在 **4 个数据集共 440 个光伏站点、多种气候区**上比较 5 种 TSFM 与传统基线；协变量感知基础模型优于基线约 **1.7–2 倍**：TabPFN-TS 在真实反馈（Real Feedback）设定误差最低（MAE 0.514 / RMSE 0.721 kWh·kWp⁻¹·d⁻¹），Chronos-2 在自反馈设定最稳健；性能对合成历史具体生成器来源不敏感，关键在于有合理的时间上下文。
- **机制借鉴与差异化启示**：直接实证了用户强调的「**电站局地元数据/属性信息对发电预测影响很大**」——即便没有真实历史功率，靠电站元数据与气象协变量构建的合理上下文就能让 TSFM 达到很高的零样本精度。这进一步支持我们在跨站共享模型中把 `metadata` 与局地物理特征放在重要位置，并可作为未来「冷启动新站」扩展讨论的背景引用。

### F10 arXiv 预印本｜Wu Y C, Sun F K, Lu L C. Channel-Dependent State Space Model for Multivariate Time Series Forecasting[EB/OL]. arXiv:2609.36453v5 (2026-09-29, v5 记录). URL: https://arxiv.org/abs/2609.36453

- **题录层级**：arXiv 预印本（2026-09-29 v5 版本，模型名 Chameleon）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 指出多变量预测中**通道独立（CI，如 PatchTST 范式）忽略跨变量依赖**，而传统通道相关（CD）易过拟合或计算昂贵；提出通道相关状态空间模型 Chameleon，通过选择性 SSM 结合卡尔曼滤波测量更新形式实现跨变量细粒度交互，且随变量数**线性扩展**；
  - 明确写道「发现 **GatedDeltaNet** 对时间序列有利的归纳偏置（favorable inductive biases of GatedDeltaNet for time series）」，将其改造为主干并结合可逆实例归一化的随机扰动提升泛化；
  - 在强相关 ODE 与 PEMS 数据上其通道独立消融版与传统 CD 方法 MSE 平均高出 **61%–178%**；在 28 个标准基准设定中 MSE 与 MAE 分别有至少 27 与 22 项优于所有基线。
- **机制借鉴与差异化启示**：**两个与我们直接相关的信号**：① Qwen3.5-4B 的核心混合层正是 **Gated DeltaNet**，而 2026 时序新架构也开始专门把 GatedDeltaNet 用于多变量时序建模——我们在 B/C 路线选 Qwen3.5 在序列状态空间归纳偏置上并不落伍；② 对气象驱动光伏而言，多变量 NWP 之间存在强物理依赖（直射/总辐射/温湿度/风速耦合），**纯通道独立（各变量各算各的最后拼一下）在强耦合场景可能损失很大**——支持我们 NWP 编码端保留跨变量信息交互（跨变量注意力或状态空间耦合），不要照搬纯通道独立。

### F11 arXiv 预印本｜Wang Y. InvDec: Inverted Decoder for Multivariate Time Series Forecasting with Separated Temporal and Variate Modeling[EB/OL]. arXiv:2510.20302v1 (2025-10-23). URL: https://arxiv.org/abs/2510.20302

- **题录层级**：arXiv 预印本（2025-10-23 提交，单作者 Yuhang Wang）。
- **摘要来源与完整度**：arXiv 官方 API `summary` 完整摘要。
- **摘要要点（完整摘要归纳）**：
  - 批评纯 PatchTST 通道独立忽略变量相关、纯 iTransformer 变量注意力牺牲时间编码；提出 InvDec 把**时间编码（patch 时间编码器）与变量级解码（在变量维度做自注意力的 inverted decoder）分开**；
  - 引入延迟变量嵌入（delayed variate embeddings，仅在时间编码之后才丰富变量专属表示以保护时间特征完整性）与自适应残差融合，动态平衡不同数据集维度下的时间与变量信息；
  - 高维数据集提升明显（相对 PatchTST 在 Electricity 321 变量 MSE 降低 20.9%、Weather 提升 4.3%、Traffic 提升 2.7%），低维 ETT 上保持竞争力，且**优势随数据集变量维度增高而增大**。
- **机制借鉴与差异化启示**：支持「**先做每个时刻的多变量联合编码或分路时间编码，再做跨变量关系融合（交叉注意力/FiLM）**」的解耦结构，并且提示跨变量建模的收益在**输入变量数量多（例如我们用 7 个 NWP + 多个局地静态/几何/二次特征）时更大**。
