# LLM 与时序基础模型方法原典、批判性证据与顶会参考笔记

> 说明：本组包含工作簿已有的 ICLR/NeurIPS/ICML/IJCAI/CCF-A 与 TKDE 方法文献，以及主文献自引追溯补入的 KDD 2025 模态对齐批评文献（M01）与发散检索发现的 AAAI 2026 多模态光伏 LLM 工作（M02）。**凡会议论文均明确标注“非 SCI 期刊、无 SCI 二区分区”**，仅作为方法原典与机制证据参考；正式期刊层面的实验与结论主张以北大核心与 SCI 二区及以上文献为支柱。仅读摘要与公开检索片段，未读全文（含已下载 PDF）。

> 视角说明：本笔记为早期阅读记录，条目正文若出现「改进主文献」字样属当时模板措辞；本项目正式定位为问题驱动、独立命名的新方法（见 `../../research_plan_cn.md`），各文献机制仅作借鉴与证据。

## 方法原典与顶会参考（CCF-A 等非 SCI 期刊来源，单列标注）（7 篇）

### #56 IJCAI｜He F, Fan J, Deng Y, et al. Weather foundation model enhanced decentralized phot…

- **完整题录**：He F, Fan J, Deng Y, et al. Weather foundation model enhanced decentralized photovoltaic power forecasting through spatio-temporal knowledge distillation[C]//Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence (IJCAI-25). 2025: 9665-9673. DOI: 10.24963/ijcai.2025/1074.
- **参考译题**：通过时空知识蒸馏利用气象基础模型增强去中心化光伏功率预测
- **期刊层级核查**：CCF-A 顶会（IJCAI，非SCI期刊分区）（tier_pass=`ccf_a`）
- **关键词**：solar photovoltaic power forecasting; model compression; multi-step forecasting
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > The solar photovoltaic power forecasting (SPPF) of a PV system is vital for the downstream power estimation. While approaches for recent decentralized PV systems require customized models for each PV installation, this method is labor-intensive and not scalable. Therefore, developing a general SPPF model for a decentralized PV system is essential. The primary challenge in developing such a model is accounting for regional weather variations. Recent advancements in weather foundation models (WFMs) offer a promising opportunity, providing accurate forecasts with reduced computational demands. However, integrating WFMs into SPPF models remains challenging due to the complexity of WFMs. This paper introduces a novel approach, spatio-temporal knowledge distillation (STKD), to efficiently adapt WFMs for SPPF. The proposed STKD-PV models leverage regional weather and PV power data to forecast p…
- **核心机制（粗读归纳）**：STKD-PV（IJCAI-25，CCF-A）：把气象基础模型 WFM 通过时空知识蒸馏（spatio-temporal knowledge distillation）适配到去中心化分布式光伏 6 h–1 天预测，比微调 WFM 和时序 SOTA 更准且更省成本、可扩展。
- **机制借鉴与差异化启示**：提供另一条绕开重型 LLM 的路线：直接蒸馏专用气象基础模型知识做区域光伏预测（6 h 到 1 天含日前边界）；若未来用户允许引入气象基础模型可对比，但依赖外部 WFM 权重较重。
- **局限与日前迁移边界**：IJCAI 顶会非 SCI 期刊；输入区域天气场（WFM 输出）非简单 4 个辐射序列；IJCAI 官方开放 PDF 已下载未读。
- **本地 PDF**：已下载并校验完整（4.87 MB，`projects/llm_power_forecast/literature/papers/id56_he.pdf`，本次粗读**未读取**）

### #76 ICLR｜Jin M, Wang S, Ma L, et al. Time-LLM: Time Series Forecasting by Reprogramming L…

- **完整题录**：Jin M, Wang S, Ma L, et al. Time-LLM: Time Series Forecasting by Reprogramming Large Language Models[C]//International Conference on Learning Representations (ICLR). 2024. arXiv: 2310.01728.
- **参考译题**：Time-LLM：通过重编程大语言模型实现时间序列预测
- **期刊层级核查**：CCF-A 顶会（ICLR，非SCI期刊分区）（tier_pass=`ccf_a`）
- **关键词**：未获取独立关键词字段（以题名与摘要术语为准）
- **摘要依据**：来源 `Semantic Scholar abstract`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Time series forecasting holds significant importance in many real-world dynamic systems and has been extensively studied. Unlike natural language process (NLP) and computer vision (CV), where a single large model can tackle multiple tasks, models for time series forecasting are often specialized, necessitating distinct designs for different tasks and applications. While pre-trained foundation models have made impressive strides in NLP and CV, their development in time series domains has been constrained by data sparsity. Recent studies have revealed that large language models (LLMs) possess robust pattern recognition and reasoning abilities over complex sequences of tokens. However, the challenge remains in effectively aligning the modalities of time series data and natural language to leverage these capabilities. In this work, we present Time-LLM, a reprogramming framework to repurpose …
- **核心机制（粗读归纳）**：Time-LLM 原典（ICLR 2024，CCF-A）：保持 LLM 主干冻结完整，用文本原型（text prototypes）线性组合重编程时序 patch 对齐两模态，Prompt-as-Prefix 丰富上下文指导重编程 patch 变换，最后投影输出预测，主打 few/zero-shot。
- **机制借鉴与差异化启示**：主文献的上游原典；明确原典本意是“backbone kept intact（冻结完整）+ text prototypes + PaP”。主文献虽用 Time-LLM 名义却未交代冻结策略、压缩词表实现与 prompt 语言，且原典在公开 LTSF 上的优势被 #78 质疑。
- **局限与日前迁移边界**：ICLR 顶会非 SCI 期刊；通用 LTSF 多数据集评估，不处理多气象协变量交叉交互。
- **本地 PDF**：已下载并校验完整（3.25 MB，`projects/llm_power_forecast/literature/papers/id76_jin.pdf`，本次粗读**未读取**）

### #77 IEEE Transactions on Knowledge and Data Engineering｜Xue H, Salim F D. PromptCast: A New Prompt-Based Learning Paradigm for Time Seri…

- **完整题录**：Xue H, Salim F D. PromptCast: A New Prompt-Based Learning Paradigm for Time Series Forecasting[J]. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(11): 6851-6864. DOI: 10.1109/TKDE.2023.3342137.
- **参考译题**：PromptCast：一种基于提示的时间序列预测新学习范式
- **期刊层级核查**：SCIE JCR Q1 / 中科院2区（tier_pass=`True`）
- **关键词**：time series forecasting; prompt learning; language models; pre-trained language models; zero-shot forecasting; generalization
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > This paper presents a new perspective on time series forecasting. In existing time series forecasting methods, the models take a sequence of numerical values as input and yield numerical values as output. The existing SOTA models are largely based on the Transformer architecture, modified with multiple encoding mechanisms to incorporate the context and semantics around the historical data. Inspired by the successes of pre-trained language foundation models, we pose a question about whether these models can also be adapted to solve time-series forecasting. Thus, we propose a new forecasting paradigm: prompt-based time series forecasting (PromptCast). In this novel task, the numerical input and output are transformed into prompts and the forecasting task is framed in a sentence-to-sentence manner, making it possible to directly apply language models for forecasting purposes. To support and…
- **核心机制（粗读归纳）**：PromptCast（IEEE TKDE 2024，SCIE 中科院2区/JCR Q1）：把数值输入输出都转为文本 prompt，将时序预测重构成 sentence-to-sentence 语言生成任务，并发布 PISA 基准；在零样本设定下比传统数值模型展现更好泛化。
- **机制借鉴与差异化启示**：代表“纯文本数值字符串化”范式；虽然其报告零样本泛化较好，但结合中文 Qwen 风电证据（离散 token 直出连续数值误差>3倍），说明数值字符串化对小数精度敏感、成本高。
- **局限与日前迁移边界**：生成文本数字在 15 min 光伏连续功率高精度回归上易受 token 离散误差影响；需要大模型逐 token 解码推理慢。
- **本地 PDF**：已下载并校验完整（3.35 MB，`projects/llm_power_forecast/literature/papers/id77_xue.pdf`，本次粗读**未读取**）

### #78 NeurIPS｜Tan M, Merrill M A, Gupta V, et al. Are Language Models Actually Useful for Time…

- **完整题录**：Tan M, Merrill M A, Gupta V, et al. Are Language Models Actually Useful for Time Series Forecasting?[C]//Advances in Neural Information Processing Systems 37 (NeurIPS 2024). 2024: 60162-60191. DOI: 10.52202/079017-1922.
- **参考译题**：大语言模型真的对时间序列预测有用吗？
- **期刊层级核查**：CCF-A 顶会（NeurIPS，非SCI期刊分区）（tier_pass=`ccf_a`）
- **关键词**：large language models; time series forecasting; ablation study; attention layers; pre-trained language models; sequential dependencies
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Large language models (LLMs) are being applied to time series forecasting. But are language models actually useful for time series? In a series of ablation studies on three recent and popular LLM-based time series forecasting methods, we find that removing the LLM component or replacing it with a basic attention layer does not degrade forecasting performance -- in most cases, the results even improve! We also find that despite their significant computational cost, pretrained LLMs do no better than models trained from scratch, do not represent the sequential dependencies in time series, and do not assist in few-shot settings. Additionally, we explore time series encoders and find that patching and attention structures perform similarly to LLM-based forecasters.
- **核心机制（粗读归纳）**：Tan et al.（NeurIPS 2024，CCF-A）：对三个流行 LLM 时序方法做系统消融，发现移除 LLM 或换成基础注意力层后精度不降反在多数情况提升；预训练 LLM 不比从头训练好、不表示时序顺序依赖、在 few-shot 也无助益；普通 patching+attention 编码器即可达到同等水平。
- **机制借鉴与差异化启示**：【批判性基石】与主文献“原版 Time-LLM 在表 2 中垫底（RMSE 83.41 全场最差）”的现象互相印证！因此改进主文献绝不能只做指标堆砌，必须包含 NoLLM（换基础注意力/patch 编码器）与随机初始化 LLM 对照，否则无法证明改进来自 LLM。
- **局限与日前迁移边界**：NeurIPS 顶会非 SCI 期刊；评估主要是标准 LTSF 基准，未含主文献这种特定协变量注意力结构——这正是我们实验要亲自验证的开放问题。
- **本地 PDF**：已下载并校验完整（7.06 MB，`projects/llm_power_forecast/literature/papers/id78_tan.pdf`，本次粗读**未读取**）

### #79 ICML｜Williams A R, Ashok A, Marcotte E, et al. Context is Key: A Benchmark for Foreca…

- **完整题录**：Williams A R, Ashok A, Marcotte E, et al. Context is Key: A Benchmark for Forecasting with Essential Textual Information[C]//Proceedings of the 42nd International Conference on Machine Learning (ICML 2025). 2025. arXiv: 2410.18959.
- **参考译题**：上下文至关重要：面向依赖关键文本信息的预测基准
- **期刊层级核查**：CCF-A 顶会（ICML，非SCI期刊分区）（tier_pass=`ccf_a`）
- **关键词**：未获取独立关键词字段（以题名与摘要术语为准）
- **摘要依据**：来源 `Semantic Scholar abstract`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Forecasting is a critical task in decision-making across numerous domains. While historical numerical data provide a start, they fail to convey the complete context for reliable and accurate predictions. Human forecasters frequently rely on additional information, such as background knowledge and constraints, which can efficiently be communicated through natural language. However, in spite of recent progress with LLM-based forecasters, their ability to effectively integrate this textual information remains an open question. To address this, we introduce"Context is Key"(CiK), a time-series forecasting benchmark that pairs numerical data with diverse types of carefully crafted textual context, requiring models to integrate both modalities; crucially, every task in CiK requires understanding textual context to be solved successfully. We evaluate a range of approaches, including statistical …
- **核心机制（粗读归纳）**：CiK - Context is Key（ICML 2025，CCF-A）：构建每个任务都“必须理解文本上下文才能成功预测”的时序+关键文本信息基准，评估统计模型、时序基础模型与 LLM，提出简单有效的 LLM prompting 方法优于所测基线，并揭示 LLM 的一些关键短板。
- **机制借鉴与差异化启示**：【与 #78 互补的正面基石】说明 LLM 并非天然无用，而是只有在文本提供“数值序列本身不包含的预测必需背景/约束/上下文”时才发挥不可替代价值！直接指导我们把文本前缀设计为“高阶物理情景/约束描述”而非冗余数值或固定任务套话。
- **局限与日前迁移边界**：ICML 顶会非 SCI 期刊；CiK 是人工构造多领域文本上下文基准，光伏 NWP 情景提示是否达到“必需文本信息”标准需靠我们的消融实验实证。
- **本地 PDF**：已下载并校验完整（2.01 MB，`projects/llm_power_forecast/literature/papers/id79_williams.pdf`，本次粗读**未读取**）

### M01（补检） KDD (CCF-A会议，非SCI)｜Zheng L N, Dong C, Zhang W E, et al. Understanding why large language models can…

- **完整题录**：Zheng L N, Dong C, Zhang W E, et al. Understanding why large language models can be ineffective in time series analysis: the impact of modality alignment[C]//KDD 2025: 4026-4037. arXiv: 2410.12326.
- **期刊层级核查**：CCF-A 顶会（KDD 2025，非SCI期刊分区）（tier_pass=`ccf_a`）
- **关键词**：modality alignment; LLM ineffectiveness; reprogramming; residual independence test
- **摘要依据**：来源 `web_search ar5iv 正文片段检索（仅用于定位方法要点）`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > 检索片段显示其核心检验模态对齐是否真正发生：提出基于残差序列一阶差分平方和与平方和之比 D=sum(e_t-e_{t-1})^2/sum(e_t^2) 的残差独立性/依赖诊断，发现 GPT-2 在部分数据上统计显著劣于 Linear 与 NoLLM 模型（无 LLM 对照）；标题与片段围绕“重编程是否真的实现了对齐”展开质疑（据 ar5iv 页面检索片段整理）。
- **核心机制（粗读归纳）**：Zheng et al. KDD 2025（CCF-A，主文献自引 [24]）：诊断 LLM 时序失效源于模态对齐不当，用残差一阶差分平方比 D 检验残差独立/依赖特征，发现 GPT-2 在部分数据集统计显著劣于 Linear 和 NoLLM 基线，质疑重编程是否真实现对齐。
- **机制借鉴与差异化启示**：【模态对齐批判基石】主文献自己引了这篇却没做 Linear/NoLLM 对照！我们直接把 Linear/NoLLM 与随机初始化 LLM 对照列为核心实验，正是补上主文献逻辑闭环的关键一环。
- **局限与日前迁移边界**：KDD 会议非 SCI 期刊；主文献引用编号在 p.1 引言区标注为 [24]，其 arXiv PDF 已下载未读。
- **本地 PDF**：已下载并校验完整（4.38 MB，`projects/llm_power_forecast/literature/papers/extra02_zheng_modality_alignment_arxiv.pdf`，本次粗读**未读取**）

### M02（补检） AAAI (CCF-A会议，非SCI)｜Authors to verify. Satellite-Text-Prompted Large Language Model for Photovoltaic…

- **完整题录**：Authors to verify. Satellite-Text-Prompted Large Language Model for Photovoltaic Power Forecasting[C]//AAAI-26. 2026. (ojs.aaai.org article 41207).
- **期刊层级核查**：CCF-A 顶会（AAAI 2026，非SCI期刊分区）（tier_pass=`ccf_a`）
- **关键词**：satellite-text-prompted LLM; photovoltaic forecasting; adaptive prompt tuning; gate zero initialization; semantic adapter
- **摘要依据**：来源 `web_search AAAI 官网 PDF 检索片段`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > 提出 Satellite-Text-Prompted LLM 光伏预测框架：Modality-Specific Encoding（Temporal-Semantic Encoder 对 PV 与 NWP 序列 patch 化后经轻量 Transformer 编码并拼接 Z_pv/Z_nwp 进语义适配器，另有卫星云图序列编码器与 RoPE）；Adaptive Prompt Tuning (APT) 用带自适应门控（gate 零初始化）的提示微调整合多模态嵌入以保留预训练知识。Table 2 消融含 w/o LLM、w/o LLM Freezing、w/o LLM Pretraining（随机初始化）与 w/o Gate Zero Initialization 均性能下降；基线含 Clear Sky 物理基线与 Time-LLM(2024)（据 AAAI 官网检索片段整理）。
- **核心机制（粗读归纳）**：Satellite-Text-Prompted LLM for PV（AAAI-26，CCF-A）：卫星云图序列编码+RoPE、PV 与 NWP 经轻量 Transformer 编码拼接后 Semantic Adapter 对齐；Adaptive Prompt Tuning (APT) 用零初始化自适应门控保留预训练知识。消融 w/o LLM、w/o LLM Freezing、w/o LLM Pretraining 及随机初始化门控均使性能下降；对比 Clear Sky 物理基线与 Time-LLM。
- **机制借鉴与差异化启示**：【零初始化门控与多模态消融的直接参照】解释了为什么主文献原版 Time-LLM 失败而有效融合多模态时 LLM 可有用：该工作有卫星图像新信息与受控零初始化门控保护预训练表示。我们借鉴“零初始化门控残差保护”和“w/o LLM / w/o pretraining 消融组”（非其卫星图像模态，保证日前数据公开可得）。
- **局限与日前迁移边界**：AAAI 会议非 SCI 期刊；依赖卫星图像序列（MMSP 私有/专用数据）与1h分辨率，日前多站光伏；OJS 下载返回 HTML 页未下 PDF，留官网页面给用户。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://ojs.aaai.org/index.php/AAAI/article/view/41207)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

