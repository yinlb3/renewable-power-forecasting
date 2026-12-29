# 英文 SCI 期刊文献粗读笔记（按机制主题分组）

> 粗读范围纪律：仅读题名、关键词、摘要（OpenAlex/S2 或检索快照节选+Highlights）与公开元数据，**未读全文**。分区核查日期 2026-12-29：严格达标组（SCIE 且中科院 1/2 区、JCR Q1/Q2）作核心论据；`tier_pass=False`（#53 *Wind Energy Science*，ESCI 且 JCR Q3）与 `tier_pass=borderline`（EPSR、CJME 等中科院 3 区但 JCR Q1/Q2 刊物）**单独标注，不作为核心结论依据**，最终“二区”按 JCR 还是中科院口径请用户确认。

> 视角说明：本笔记为早期阅读记录，条目正文若出现「改进主文献」字样属当时模板措辞；本项目正式定位为问题驱动、独立命名的新方法（见 `../../research_plan_cn.md`），各文献机制仅作借鉴与证据。

## 主题一：英文 SCI 期刊中的 LLM/大模型功率预测（严格分区口径内与边缘单列）（14 篇）

### #44 Applied Energy｜Fan Y, Song T, Feng C, et al. Wind power forecasting using foundation large time…

- **完整题录**：Fan Y, Song T, Feng C, et al. Wind power forecasting using foundation large time series models enhanced by time series prompt in exogenous and tuning forms[J]. Applied Energy, 2025, 400: 126535. DOI: 10.1016/j.apenergy.2025.126535.
- **参考译题**：基于外生与微调时序提示增强大时间序列基础模型的风电功率预测
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：wind power forecasting; prompt tuning; parameter-efficient fine-tuning; exogenous variables; foundation models; timer
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Large Time Series Models (LTSMs) hold broad application prospects in the field of energy, where time series analysis plays an important role in various practical downstream tasks such as power forecasting. However, the neglect of exogenous variables and limitations of full fine-tuning have hindered their adaptation to downstream tasks. Proposing the concept of Time Series Prompt (TSP), this work develops a TSP-based scheme to integrate exogenous variables into foundation LTSMs together with Parameter-Efficient Fine-Tuning (PEFT)…
- **作者 Highlights（检索快照）**：Time series prompts for downstream adaptation of foundation large time series models; Prompt construction method for introduction of exogenous variables; Parameter-efficient prompt tuning for foundation large time series models.
- **核心机制（粗读归纳）**：提出 Time Series Prompt (TSP) 概念，以时序提示把外生变量引入大时间序列基础模型（LTSM，关键词 timer），并结合 PEFT 参数高效微调解决全量微调代价与 LTSM 忽视外生变量问题。
- **机制借鉴与差异化启示**：【强相关证据】针对“基础模型忽视外生变量+全量微调贵”提出专门的外生变量提示构建与 PEFT，支持我们用显式外生/气象提示而非把协变量简单拼进数值通道的做法。
- **局限与日前迁移边界**：对象是 LTSM（大时间序列模型，非文本 LLM BERT）做风电；摘要为检索节选+Highlights，具体 TSP 张量构造需全文核对（闭源未下）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2025.126535)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #45 Applied Energy｜Meng Q, Gao Y, He Y, et al. PowerMistral: A data-efficient wind power forecastin…

- **完整题录**：Meng Q, Gao Y, He Y, et al. PowerMistral: A data-efficient wind power forecasting framework leveraging pre-trained large language models[J]. Applied Energy, 2026, 411: 127625. DOI: 10.1016/j.apenergy.2026.127625.
- **参考译题**：PowerMistral：利用预训练大语言模型的数据高效风电功率预测框架
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：wind power forecasting; few-shot learning; large language models; Mistral-7B; pre-trained language model fine-tuning; time series feature extraction
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > As energy systems decarbonize worldwide, wind power has become a pillar of sustainable development with rapidly expanding capacity; however, many new wind farms lack historical operational data, which can impair the accuracy and reliability of traditional forecasting models. To address this challenge, we present PowerMistral, a novel framework for few-shot wind power forecasting…
- **作者 Highlights（检索快照）**：PowerMistral enables few-shot wind power forecasting with a compact model; Two-step training: first extract features, then apply targeted fine-tuning; A gated multi-scale network captures short and long term patterns using prompts; Advanced time encoding and domain-specific numeric features enrich the inputs; Across six Tianjin wind farms, forecast errors drop by up to 75%.
- **核心机制（粗读归纳）**：PowerMistral 基于 Mistral-7B 做少样本风电：紧凑模型先提特征再针对性微调的两步训练，门控多尺度网络用提示捕捉长短模式，高级时间编码与领域数值特征丰富输入（天津 6 风场误差最多降 75%）。
- **机制借鉴与差异化启示**：支持“多尺度门控 + 提示 + 领域数值特征编码 + 冻结主干少样本适配”组合在新能源 LLM 中有效；其强调 compact/data-efficient 也提示主文献全参数 BERT 成本高。
- **局限与日前迁移边界**：风电少样本（非明确日前）；“最多降 75%”是极值宣传口径；用 Mistral-7B 权重与显存成本远高于主文献 BERT；摘要为节选（闭源未下）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2026.127625)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #55 IEEE Transactions on Sustainable Energy｜Zhang H, Yang J, Fan S, et al. An ultra-short-term distributed photovoltaic powe…

- **完整题录**：Zhang H, Yang J, Fan S, et al. An ultra-short-term distributed photovoltaic power forecasting method based on GPT[J]. IEEE Transactions on Sustainable Energy, 2025, 16(4): 2746-2754. DOI: 10.1109/TSTE.2025.3564975.
- **参考译题**：基于 GPT 的超短期分布式光伏功率预测方法
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：ultra-short-term forecasting; generative pre-trained transformer; virtual data generation; data scarcity; transformer fine-tuning; attention mechanism
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > With a lot of distributed photovoltaic (PV) stations connected to the grid, improving the accuracy of power prediction is helpful to safe and economical operation of the power system. However, most existing methods face challenges in dealing with data scarcity and random fluctuations. This paper proposes an ultra-short-term distributed PV power forecasting method based on Generative Pre-trained Transformer (GPT). Firstly, virtual distributed PV power data is generated with different spatial resolutions. Next, the generated data is used to pre-train a Transformer-based model for predicting PV power from 15 minutes to 4 hours. Finally, fine-tuning the model on real PV stations with a small data volume. The attention mechanism can learn correlations from lots of historical power data by pre-training. Fine-tuning can realize lightweight deployment and accurate prediction on newly built PV st…
- **核心机制（粗读归纳）**：生成不同空间分辨率的虚拟分布式光伏数据预训练 Transformer（12.63M 和 103M 参数两种规模），再在真实光伏电站小样本微调 15 min–4 h 预测；仅 1 个月真实数据时 RMSE 比 LSTM/线性/Transformer 平均降 37.22%/32.92%/10.87%。
- **机制借鉴与差异化启示**：【强相关证据】证明“大规模合成/虚拟光伏数据预训练 + 少量真实微调”能大幅缓解新建分布式光伏数据匮乏，且预训练注意力确实从历史功率中学到相关（对纯数据不足问题有效）；对比主文献纯跨区直接零样本提供替代路线。
- **局限与日前迁移边界**：超短期 15 min–4 h；虽名 GPT 但实为生成式预训练 Transformer 时序模型（非文本 LLM 提示推理）；合成数据分布真实性决定上限；闭源未下 PDF（摘要完整来自 OpenAlex）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1109/TSTE.2025.3564975)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #72 Engineering｜Yan J, Li Y, Wang H, Han S, Shang W, Liu Y. Wind Power Forecasting Based on Larg…

- **完整题录**：Yan J, Li Y, Wang H, Han S, Shang W, Liu Y. Wind Power Forecasting Based on Large Time Series Model[J/OL]. Engineering, 2025(in press). DOI: 10.1016/j.eng.2025.11.007.
- **参考译题**：基于大时间序列模型的风电功率预测
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（IF 12.2）（tier_pass=`True`）
- **关键词**：wind power forecasting; Moirai; few-shot learning; zero-shot learning; foundation models; data scarcity
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > To address the insufficient forecasting accuracy in newly built wind farms due to a lack of historical data, we propose wind power forecasting methods based on the Moirai large time series model. For the few‑shot scenario, we fine‑tune Moirai on limited local samples, leveraging its generic time series representations learned from the large‑scale LOSTA dataset and adapting them to the target wind farm to mitigate overfitting under data scarcity. In the zero-shot scenario, we further pre‑train Moirai on a large‑scale, heterogeneous wind‑power dataset to build a large wind power forecasting foundation model with adaptive mapping dimensions. Experiments demonstrate that our few-shot approach significantly outperforms conventional deep neural networks under data–scarce conditions, meanwhile, our zero‑shot foundation model for wind‑power forecasting achieves 86.57% accuracy for ultra‑short‑te…
- **核心机制（粗读归纳）**：基于 Moirai 大时间序列模型：少样本场景在有限本地样本上微调 Moirai 利用 LOSTA 大规模通用表示缓解过拟合；零样本场景进一步在大规模异构风电数据上继续预训练 Moirai 构建自适应映射维度的大风电基础模型（超短期准确率 86.57%，短期 77.59%）。
- **机制借鉴与差异化启示**：【强相关证据】来自中科院1区 Engineering：揭示通用时序大模型直接零样本不够，真正强零样本需要在“大规模异构领域功率数据”上继续领域预训练；同时少样本微调能借力通用表示。主文献只在单一地区 6 成数据上训练就称零样本，按 Moirai 证据其跨分布能力必然有限。
- **局限与日前迁移边界**：Moirai 是数值时序基础模型非文本 LLM；需要大规模多风场预训练语料；金色 OA 但 PDF 在 ScienceDirect，脚本遇 403 未下，已给用户留浏览器免费下载链接。
- **PDF 下载状态**：未下载。原因：曾尝试官方候选 PDF 直链但未返回有效 PDF（或返回 HTML 登录/预览页），已停止重试
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.eng.2025.11.007)；[打开链接 2](https://www.sciencedirect.com/science/article/pii/S2095809925007246/pdf)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D01（补检） Expert Systems with Applications｜Duan Z, Bian C, Yang S, et al. Prompting large language model for multi-location…

- **完整题录**：Duan Z, Bian C, Yang S, et al. Prompting large language model for multi-location multi-step zero-shot wind power forecasting[J]. Expert Systems with Applications, 2025, 282: 127436. DOI: 10.1016/j.eswa.2025.127436.
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：wind power forecasting; hard-soft hybrid prompt; large language model; zero-shot forecasting; multi-location
- **摘要依据**：来源 `web_search ScienceDirect 摘要快照节选`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Wind power forecasting (WPF) is essential for the safe integration of renewable energy into the power grid. Despite the emergence of various predictors, they still face two challenges: 1) the predetermined forecasting horizon lacks the capabilities to make predictions over varying time steps, hindering flexible short- and long-term applications; 2) the chaotic nature of wind speeds under dynamic geographic and atmospheric conditions introduces mutation at certain time that complicates prediction and leads to large errors. To address these issues, a hard-soft hybrid prompt learning method is proposed to harness the potential of a large language model (LLM) for WPF. A hard prompt generator is proposed to redefine WPF as a language modeling task. It can leverage the powerful repr…（检索摘要快照节选，后半段略）
- **核心机制（粗读归纳）**：北航团队硬-软混合 prompt 风电零样本（ESWA Q1）：hard prompt generator 将 WPF 重定义为语言建模任务处理可变预测步长，配合软提示处理风速突变与多位置泛化。
- **机制借鉴与差异化启示**：说明“硬软混合 prompt + 多位置零样本风电”在 Q1 期刊已被占据；我们不能把简单软硬混合 prompt 当主创新，而要把硬/软部分绑定到物理诊断与晴空约束上。
- **局限与日前迁移边界**：风电语言建模式输出可能同样面临数值 token 精度问题（摘要节选未详述解码方式）；闭源未下。
- **PDF 下载状态**：未下载。原因：闭源（Unpaywall 显示非 OA），未自动下载，需用户经机构权限下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.eswa.2025.127436)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D02（补检） Renewable Energy｜Duan Z, Yang S, et al. Zero-shot forecasting of volatile wind power against data…

- **完整题录**：Duan Z, Yang S, et al. Zero-shot forecasting of volatile wind power against data missing with large language model through attentive residual prompt tuning[J]. Renewable Energy, 2026, 257: 124808. DOI: 10.1016/j.renene.2025.124808.
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：Data missing; Large language model; Prompt tuning; Wind power forecasting; Zero-shot forecasting
- **摘要依据**：来源 `NSTL 检索摘要片段`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate wind power forecasting (WPF) is critical for maintaining supply-demand balance in smart grids. However, the inherent randomness of meteorological conditions and frequent operational data missing hinder accuracy… 采用 attentive residual prompt tuning 在提示调优子空间支持零样本缺失数据下预测，并以 hybrid soft-hard prompt fusion 融入 WPF 领域知识增强对未见风场的零样本外推（据 NSTL 摘要片段整理）。
- **核心机制（粗读归纳）**：Duan 等 Renewable Energy Q1：面向缺失数据与未见风场零样本，提出 attentive residual prompt tuning 在提示子空间调整 LLM，并用软硬混合 prompt 融合注入 WPF 领域知识增强零样本外推。
- **机制借鉴与差异化启示**：“残差提示（residual prompt tuning）”与“知识注入软提示”已用于风电零样本；我们的情景软提示差异化在于原型检索+晴空物理诊断门控，且对象含气象协变量时间对齐。
- **局限与日前迁移边界**：风电超短期/短期未明确日前；闭源未下（Unpaywall 确认非 OA）。
- **PDF 下载状态**：未下载。原因：闭源（Unpaywall 显示非 OA），未自动下载，需用户经机构权限下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.renene.2025.124808)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D03（补检） Renewable Energy｜Meng/Chen et al. (作者以 DOI 页为准). PEFT-based large language model for wind power f…

- **完整题录**：Meng/Chen et al. (作者以 DOI 页为准). PEFT-based large language model for wind power forecasting and risk-tunable energy scheduling in microgrids[J]. Renewable Energy, 2026, 261: 125297. DOI: 10.1016/j.renene.2026.125297.
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：PEFT; LoRA; large language model; wind power forecasting; Wasserstein distance; risk-tunable scheduling
- **摘要依据**：来源 `web_search ScienceDirect 摘要快照节选`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > The increasing penetration of uncertain wind power in microgrids challenges scheduling, security, and reliability. To enhance forecast performance, this paper proposes a new method utilizing a large language model (LLM) with parameter-efficient fine-tuning (PEFT) technique, specifically Low-Rank Adaptation (LoRA) for wind power forecasting. Leveraging LLMs' superior pattern recognition and contextual understanding capabilities, the historical wind power data, meteorological inputs, and relevant context are used in text-based prompts via a supervised instruction fine-tuning strategy. This enables the model to capture complex dependencies and predict future output. Building on the LLM forecasts, a data-driven, risk-tunable uncertainty set based on the Wasserstein distance is dev…（检索快照节选）
- **核心机制（粗读归纳）**：Renewable Energy Q1：用 LoRA 对 LLM 做监督指令微调，把历史功率、气象输入和上下文组织成 text-based prompts 预测未来风电，预测后接基于 Wasserstein 距离的风险可调不确定性集用于微网调度。
- **机制借鉴与差异化启示**：进一步证实“把功率和气象数值写成文本 prompt + LoRA 指令微调”已发表；我们坚决采用连续张量输入+连续回归残差头，避免长串浮点数字符串。
- **局限与日前迁移边界**：文本数值 prompt 推理延迟和 token 长度成本高；闭源未下。
- **PDF 下载状态**：未下载。原因：闭源（Unpaywall 显示非 OA），未自动下载，需用户经机构权限下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.renene.2026.125297)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D04（补检） Electric Power Systems Research｜Authors to verify. Photovoltaic power forecasting based on large language models…

- **完整题录**：Authors to verify. Photovoltaic power forecasting based on large language models: A prompt-learning and two-stage fine-tuning approach[J]. Electric Power Systems Research, 2026: 112461. DOI: 10.1016/j.epsr.2025.112461.
- **期刊层级核查**：SCIE 中科院3区 / JCR Q2（按中科院口径不达二区，仅作防撞车参考）（tier_pass=`borderline`）
- **关键词**：photovoltaic power forecasting; prompt learning; two-stage fine-tuning; LLM; zero-shot; few-shot
- **摘要依据**：来源 `web_search Highlights + 摘要首句`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Highlights: 提出基于提示与两阶段微调的光伏发电预测新范式应对 few/zero-shot；构建首个用于 prompt-based learning 的光伏数据集，将时序数据转化为文本提示以激发 LLM 上下文推理；时序数据与自然环境语义对齐；两阶段微调加快收敛并优化任务-模型对齐（据 Highlights 与摘要首句整理，Abstract 正文未完整显示）。
- **核心机制（粗读归纳）**：EPSR（JCR Q2 但中科院3区，边缘口径不作核心论据）光伏 LLM prompt-learning 与两阶段微调：把时序数据转文本 prompt 建光伏提示学习数据集，两阶段微调加速收敛并改善任务对齐以应对 few/zero-shot。
- **机制借鉴与差异化启示**：与主文献改进最直接的竞品题目之一！因其中科院3区只作防撞车参考；它的“时序转文本 prompt+两阶段微调”路线已被发表，促使我们走“非文本化数值连续通路+物理情景语义前缀”的差异化路线。
- **局限与日前迁移边界**：中科院3区不满足严口径 SCI 二区；闭源未下。
- **PDF 下载状态**：未下载。原因：闭源（Unpaywall 显示非 OA），未自动下载，需用户经机构权限下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.epsr.2025.112461)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D05（补检） Expert Systems with Applications｜Authors to verify. TSFFA-LLM: Frequency-time fusion for LLM-empowered time serie…

- **完整题录**：Authors to verify. TSFFA-LLM: Frequency-time fusion for LLM-empowered time series forecasting[J]. Expert Systems with Applications, 2026: 134915. DOI: 10.1016/j.eswa.2026.134915.
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：LLM time series forecasting; DCT dual attention; hyperspherical attention; frequency-time fusion
- **摘要依据**：来源 `web_search 摘要节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > With the notable reasoning capabilities of Large Language Models (LLMs) demonstrated in the cross-modal tasks, exploiting the advantages of LLMs to enhance the accuracy of Multivariate Time Series Forecasting (MTSF) has become a key research focus. However, the existing methods struggle to effectively capture complex temporal dependencies and address modality differences when integrating LLMs with time series data. To tackle these challenges…（Highlights 补充：DCT-based dual-attention captures multi-scale periodic patterns; Hyperspherical attention aligns time-series and text embeddings; Strong few-shot/zero-shot generalization）
- **核心机制（粗读归纳）**：TSFFA-LLM（ESWA 中科院1区Top）：DCT 频域-时域双注意力捕捉多尺度周期模式，超球面注意力（hyperspherical attention）对齐时序与文本嵌入，解决时序依赖与模态差异，7 基准上超 14 个基线并有 few/zero-shot 泛化。
- **机制借鉴与差异化启示**：支持“模态对齐方式本身比堆 LLM 层数更关键”（与 Zheng et al. KDD 的模态对齐失效论呼应）；可借鉴归一化/角度相似度思想缓解主文献每头仅 2 维的数值不稳定 softmax，但频域 DCT 主线我们不必照搬。
- **局限与日前迁移边界**：通用多变量时序基准而非新能源气象协变量预测；闭源未下。
- **PDF 下载状态**：未下载。原因：闭源（Unpaywall 显示非 OA），未自动下载，需用户经机构权限下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.eswa.2026.134915)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D06（补检） Energy Conversion and Management｜Authors to verify. CMLLM: A novel cross-modal large language model for wind powe…

- **完整题录**：Authors to verify. CMLLM: A novel cross-modal large language model for wind power forecasting[J]. Energy Conversion and Management, 2025: 119673. DOI: 10.1016/j.enconman.2025.119673.
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：cross-modal LLM; wind power forecasting; data-to-text conversion; prior knowledge prompt prefix; SCADA
- **摘要依据**：来源 `web_search 摘要节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate short-term wind power forecasting is crucial for ensuring grid stability and optimizing the operation of wind farm-energy storage systems. However, the inherent randomness and high variability of wind energy present significant challenges to wind power forecasting. To leverage the powerful reasoning capabilities and high-level knowledge of large language models for accurately extracting features from non-stationary…（Highlights：跨模态数据处理将数据转文本模态；设计基于先验知识的 prompt prefix 模块提升精度；真实 SCADA 数据验证）
- **核心机制（粗读归纳）**：CMLLM（ECM 中科院1区Top）：设计跨模态数据处理把数值数据转文本模态，并设计“基于先验知识的 prompt prefix 模块”提升风电 LLM 精度（真实 SCADA 验证）。
- **机制借鉴与差异化启示**：警示“基于先验知识的 prompt prefix”概念已在风电 LLM 提出；我们的前缀必须突出“逐样本由合法未来气象预报在线计算的物理诊断实时生成+原型检索软提示”，而非固定先验知识段落。
- **局限与日前迁移边界**：风电 SCADA 跨模态转换细节在摘要节选外；闭源未下。
- **PDF 下载状态**：未下载。原因：闭源（Unpaywall 显示非 OA），未自动下载，需用户经机构权限下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.enconman.2025.119673)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D07（补检） Energy Conversion and Management｜Authors to verify. BERT4ST: Fine-tuning pre-trained large language model for win…

- **完整题录**：Authors to verify. BERT4ST: Fine-tuning pre-trained large language model for wind power forecasting[J]. Energy Conversion and Management, 2024, 309: 118331. DOI: 10.1016/j.enconman.2024.118331.
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：BERT fine-tuning; spatial and temporal patches; wind power forecasting; spatio-temporal encoding
- **摘要依据**：来源 `web_search 摘要节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate forecasting of wind power generation is essential for ensuring power safety, scheduling various energy sources, and improving energy utilization… Highlights: 利用预训练 BERT 分别挖掘 patch 的时间与空间依赖；重设面向风电预测的时间与空间位置编码；采用多阶段微调机制；在区域风电预测中验证。
- **核心机制（粗读归纳）**：BERT4ST（ECM 中科院1区Top）：微调预训练 BERT 用于区域风电时空预测，重设专门的时间与空间位置编码并采用多阶段微调机制。
- **机制借鉴与差异化启示**：主文献同样用 BERT 却未写空间/时间位置编码适配；BERT4ST 证明为时序任务重设位置编码和多阶段微调对 BERT 迁移很重要。
- **局限与日前迁移边界**：多区域时空风电微调，非 Time-LLM 重编程路线；闭源未下。
- **PDF 下载状态**：未下载。原因：闭源（Unpaywall 显示非 OA），未自动下载，需用户经机构权限下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.enconman.2024.118331)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D08（补检） IEEE Transactions on Sustainable Energy｜Yu M, Han J, Wu H, et al. Short-Term Wind Power Prediction Based on Wind2vec-BER…

- **完整题录**：Yu M, Han J, Wu H, et al. Short-Term Wind Power Prediction Based on Wind2vec-BERT Model[J]. IEEE Transactions on Sustainable Energy, 2025, 16(2): 933-944.
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：Wind2vec-BERT; BERT bidirectional attention; variable interaction; GARCH post-processing
- **摘要依据**：来源 `web_search IEEE Xplore 摘要快照`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > In the era of new energy development, the requirements for all aspects of short-term wind power forecasting tasks are increasing day by day. However, the power condition of wind farms is naturally stochastic and variable… Current neural network approaches focus only on the propagation of unidirectional attention and ignore the interaction of input variables. To further improve the accuracy of wind power prediction, this paper explores the application of BERT… At the same time, GARCH series models are used for analysis and optimization after the prediction results are obtained（IEEE Xplore 摘要快照节选）
- **核心机制（粗读归纳）**：Wind2vec-BERT（IEEE TSTE 中科院1区Top/JCR Q1）：批评单向注意力忽略输入变量交互，探索 BERT 双向注意力用于风电功率预测，并在预测后用 GARCH 系列模型后处理优化。
- **机制借鉴与差异化启示**：支持“双向注意力+变量交互建模”在 BERT 时序中的合理性；GARCH 后处理属于方差/波动校准而非点预测结构改进，我们只做参考。
- **局限与日前迁移边界**：IEEE Xplore 页摘要为节选；闭源未下（脚本不抓 IEEE）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://ieeexplore.ieee.org/document/10745561)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D09（补检） Chinese Journal of Mechanical Engineering｜Authors to verify. Modality alignment-driven large language model for wind farm …

- **完整题录**：Authors to verify. Modality alignment-driven large language model for wind farm power forecasting[J]. Chinese Journal of Mechanical Engineering, 2026: 100218. DOI: 10.1016/j.cjme.2026.100218.
- **期刊层级核查**：SCIE JCR Q1 但中科院3区（边缘口径，非核心论据）（tier_pass=`borderline`）
- **关键词**：modality alignment; large language model; wind farm power forecasting; data scarcity
- **摘要依据**：来源 `web_search 金色OA页摘要节选`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate forecasting of wind farm power output plays a vital role in grid dispatching… However, applying LLMs in this domain remains challenging, primarily because they require substantial amounts of data and impose stringent deployment requirements. In practice, harsh environments make it difficult to collect sufficient power data to meet demand…（CC BY Open Access 页面摘要快照节选，题名指向模态对齐驱动的 LLM）
- **核心机制（粗读归纳）**：模态对齐驱动 LLM 风电场功率预测（CJME，JCR Q1 但中科院3区，边缘口径）：金色 OA 开放获取，聚焦 LLM 在风场数据匮乏与部署约束下的模态对齐问题。
- **机制借鉴与差异化启示**：与主文献“模态对齐+数据匮乏”主题极近，但因中科院3区只作参考；建议用户在浏览器免费下载其 OA PDF 核对具体对齐模块以进一步防撞车。
- **局限与日前迁移边界**：中科院3区；脚本因 SD 403 未下载 PDF（留免费浏览器链接）。
- **PDF 下载状态**：未下载。原因：金色开放获取（浏览器可免费下载），但 PDF 位于 ScienceDirect（对本机脚本返回 403 已熔断），留给用户在浏览器下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.cjme.2026.100218)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### D11（补检） Advanced Engineering Informatics｜Authors to verify. Action prompt integration in large language models for time s…

- **完整题录**：Authors to verify. Action prompt integration in large language models for time series forecasting of nuclear power industry systems[J]. Advanced Engineering Informatics, 2026: 105033. DOI: 10.1016/j.aei.2026.105033.
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：action prompt; APiLLM; STL decomposition; trainable prompt memory; attention bias
- **摘要依据**：来源 `web_search Highlights + 摘要首句`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Highlights: APiLLM 面向安全关键流程系统的动作引导预测；用 STL 监督解耦趋势、季节与残差分量；通过可训练提示记忆（trainable prompt memory）检索可迁移时序模式；用 SDPA 兼容的 attention bias 高亮动作诱导的时间区间（据 Highlights 与摘要首段整理）。
- **核心机制（粗读归纳）**：APiLLM（Advanced Engineering Informatics 中科院1区Top）：核电过程系统动作引导预测；STL 监督解耦趋势/季节/残差，可训练提示记忆检索可迁移时序模式，SDPA 兼容 attention bias 高亮动作诱导时间区间。
- **机制借鉴与差异化启示**：借其“可训练提示记忆库检索”与“注意力偏置注入”机制思想（均通用时序技术），迁移为天气情景向量检索软提示原型与相对时间间隔注意力偏置，不搬核电动作设定。
- **局限与日前迁移边界**：工业过程系统（含人工操作变量），非新能源；金色 OA 但 PDF 在 SD，脚本未下留浏览器免费链接。
- **PDF 下载状态**：未下载。原因：金色开放获取（浏览器可免费下载），但 PDF 位于 ScienceDirect（对本机脚本返回 403 已熔断），留给用户在浏览器下载
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.aei.2026.105033)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

## 主题二：迁移学习、域适应、少样本与数据不足（5 篇）

### #46 Energy｜Jin H, Yang G, Dong S, et al. Wind power forecasting for newly built wind farms …

- **完整题录**：Jin H, Yang G, Dong S, et al. Wind power forecasting for newly built wind farms based on deep learning with dual-stage attention mechanism and adaptive transfer learning[J]. Energy, 2025, 335: 138275. DOI: 10.1016/j.energy.2025.138275.
- **参考译题**：基于双阶段注意力机制与自适应迁移学习的深度学习新建风电场功率预测
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：wind power forecasting; transfer learning; LSTM; maximal information coefficient; evolutionary optimization; spatiotemporal feature extraction
- **摘要依据**：来源 `web_search (pure.bit.edu.cn 机构库摘要快照节选)`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate wind power forecasting (WPF) is critical for optimal wind power scheduling. While deep learning methods are effective for WPF modeling, they struggle with insufficient data for newly built wind farms. To address this issue, we propose a long short-term memory network (LSTM) with dual-stage attention and adaptive transfer learning (检索摘要节选，末尾截断；另参考关键词与机构库题录)。
- **核心机制（粗读归纳）**：面向新建风电场数据不足，用带双阶段注意力机制与自适应迁移学习的 LSTM 预测（结合关键词：最大信息系数 MIC、进化优化、时空特征提取）。
- **机制借鉴与差异化启示**：双阶段注意力+自适应迁移针对新建场站冷启动有效，说明跨站迁移宜按源-目标相似度自适应调整权重。
- **局限与日前迁移边界**：摘要仅获机构库首段节选；未在 openalex/S2 直接收录摘要，具体网络细节不可凭题录臆测。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.energy.2025.138275)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #48 IEEE Transactions on Power Systems｜Pan C, Wen S, Zhu M, et al. Hedge backpropagation based online LSTM architecture…

- **完整题录**：Pan C, Wen S, Zhu M, et al. Hedge backpropagation based online LSTM architecture for ultra-short-term wind power forecasting[J]. IEEE Transactions on Power Systems, 2024, 39(2): 4179-4192. DOI: 10.1109/TPWRS.2023.3304898.
- **参考译题**：基于对冲反向传播在线 LSTM 架构的超短期风电功率预测
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：ultra-short-term wind power forecasting; concept drift detection; wind power fluctuation; offshore wind farms; economic dispatch
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Owing to the global concern for serious energy crises and increased greenhouse gas emissions, the wind energy capacity has grown rapidly in recent years. However, due to weather variations, dramatic power fluctuations exacerbate the uncertainty of wind power generation. To enhance stability and maximize utilization, the precise prediction of wind power is critical for providing a reliable reference for economic dispatch and energy efficiency improvement. In this article, a novel hedge backpropagation-based online LSTM architecture is developed to predict ultra-short-term wind power outputs. The proposed architecture consists of a hedge backpropagation mechanism, an online deep learning algorithm and a concept drift detection scheme to adaptively enhance prediction accuracy by updating the capacity of the conventional LSTM model. Furthermore, several types of historical data from an offsh…
- **核心机制（粗读归纳）**：对冲反向传播在线 LSTM 架构 + 概念漂移检测自适应更新模型容量应对超短期剧烈波动（与中文 #3 同团队路线）。
- **机制借鉴与差异化启示**：概念漂移检测作为分布变化信号可辅助判断何时降低预训练先验权重（门控思路），但不宜直接做日前在线模型扩容。
- **局限与日前迁移边界**：超短期在线学习，非 LLM。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1109/TPWRS.2023.3304898)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #51 Energy｜Tang Y, Zhang S, Zhang Z. A privacy-preserving framework integrating federated l…

- **完整题录**：Tang Y, Zhang S, Zhang Z. A privacy-preserving framework integrating federated learning and transfer learning for wind power forecasting[J]. Energy, 2024, 286: 129639. DOI: 10.1016/j.energy.2023.129639.
- **参考译题**：融合联邦学习与迁移学习的风电功率预测隐私保护框架
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：wind power forecasting; federated learning; transfer learning; data privacy; limited training data; wind turbines
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Data-driven approaches show significant potential in accurately forecasting the power generation of wind turbines. However, it suffers from a lack of training data in various scenarios. Transfer learning has been employed as a solution to address the issue of limited data by leveraging data from other turbines. However, the conventional centralized training approach raises concerns about data privacy risks. In this study, we propose…
- **作者 Highlights（检索快照）**：Privacy-preserving framework integrating federated learning and transfer learning; FL extracts shared knowledge across source domain turbines; TL updates pre-trained global model to fit target turbine.
- **核心机制（粗读归纳）**：联邦学习在源域机组间提取共享知识（保护数据隐私），迁移学习把全局预训练模型更新适配到目标机组（解决目标数据少问题）。
- **机制借鉴与差异化启示**：隐私保护跨场站预训练是大方向之一，但在公开数据科研复现阶段非核心矛盾。
- **局限与日前迁移边界**：联邦训练通信与多方协调成本高；摘要节选（闭源未下）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.energy.2023.129639)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #61 Applied Energy｜Yan K, Liu J, Zhang J, et al. Robust photovoltaic forecasting under severe data …

- **完整题录**：Yan K, Liu J, Zhang J, et al. Robust photovoltaic forecasting under severe data missingness via multi-domain collaboration and covariate interaction[J]. Applied Energy, 2025, 401: 126771. DOI: 10.1016/j.apenergy.2025.126771.
- **参考译题**：基于多域协同与协变量交互的严重数据缺失下鲁棒光伏预测
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：photovoltaic power forecasting; missing data; covariate interactions; multivariate singular spectrum analysis; signal decomposition; solar irradiance
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > High-quality photovoltaic (PV) power forecasting is essential for efficient energy management and reliable grid integration, yet real-world data are often plagued by extensive missingness in both target and auxiliary variables. To address this challenge, we propose MDCTL-MCI, a missingness-aware forecasting framework that jointly leverages signal decomposition, multi-scale covariate interaction, and multi-domain collaborative transfer learning. First, multivariate singular spectrum analysis (MSSA) denoises and reconstructs incomplete time series, enhancing underlying temporal structures without explicit imputation. Next, a lightweight multiscale covariate interaction (MCI) module models interactions among reconstructed PV power, global horizontal irradiance, direct normal irradiance, and total solar irradiance at varying temporal resolutions, capturing both local fluctuations and global …
- **核心机制（粗读归纳）**：MDCTL-MCI：多元奇异谱分析（MSSA）去噪重构缺失序列（不显式插补）；轻量多尺度协变量交互 MCI 模块在不同时间分辨率建模 PV 功率与 GHI/DNI/总辐照间交互；多源域协同迁移聚合成全局模型，微调时冻结除输出层外全部参数（完整数据平均精度+10.5%，缺失数据+15.3%）。
- **机制借鉴与差异化启示**：【强相关证据】三点皆可借鉴：1) 显式多尺度协变量交互模块建模功率与多种辐照量（GHI/DNI 等）交互而非只做通用通道注意力；2) 跨站点迁移时“冻结除输出/适配层外全部参数”在小样本下高效；3) 多源域知识聚合优于单一源域。
- **局限与日前迁移边界**：输入含 PV 功率与辐照重构（超短期/短期缺失鲁棒场景），非 LLM；PDF 已从机构库合规下载但未读全文。
- **本地 PDF**：已下载并校验完整（13.04 MB，`projects/llm_power_forecast/literature/papers/id61_yan.pdf`，本次粗读**未读取**）

### #63 Applied Energy｜Bashyal A, Bangre C P, Boroukhian T, et al. Unsupervised domain adaptation frame…

- **完整题录**：Bashyal A, Bangre C P, Boroukhian T, et al. Unsupervised domain adaptation framework for photovoltaic power forecasting using variational auto-encoders[J]. Applied Energy, 2025, 400: 126606. DOI: 10.1016/j.apenergy.2025.126606.
- **参考译题**：基于变分自编码器的光伏功率预测无监督域适应框架
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：unsupervised domain adaptation; photovoltaic power forecasting; variational autoencoder; transfer learning; feature space alignment; renewable energy forecasting
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > The global transition towards renewable energy sources necessitates accurate forecasts of such energy sources for efficient grid management. While deep learning models offer effective solutions for intermittent renewable energy forecasts, they face challenges due to their inherent data intensity. Transfer learning methods have emerged as valuable tools to address such challenges. However, existing transfer learning frameworks used in renewable energy forecasting, require a significant amount of labelled training data for fine-tuning and knowledge transfer, limiting their applicability to scenarios where abundant data are available. This paper introduces a domain adaptation framework that enables seamless knowledge transfer from forecasting models trained with abundant data to models that need to be trained without labelled data. The proposed domain adaptation framework, leverages variati…
- **核心机制（粗读归纳）**：无监督域适应框架：生成式 VAE 利用变分推断对齐源域与目标域特征空间，无需目标域带标签数据微调即可把知识迁移到无标签目标域（不同配置太阳能公园验证可复制性）。
- **机制借鉴与差异化启示**：【直接相关证据】主文献零样本是“源域训练直接搬过去测”，而未利用目标域无标签序列做特征对齐；引入 VAE/无监督域适应对齐目标域特征空间可真正提升分布偏移下的零样本能力（且只用目标域历史气象/功率无标签数据需注意业务时点合法性）。
- **局限与日前迁移边界**：光伏无监督域适应非 LLM；若在预测日前完全无目标域功率历史，特征空间对齐只能用目标域历史气象/物理分布，需明确无标签样本的可见时间边界。PDF 未自动下载（SD 闭源/混合 landing），留链接。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2025.126606)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

## 主题三：NWP 误差重构、多源气象物理信息融合（7 篇）

### #42 Applied Energy｜Gao J, Cheng Y, Zhang D, et al. Physics-constrained wind power forecasting align…

- **完整题录**：Gao J, Cheng Y, Zhang D, et al. Physics-constrained wind power forecasting aligned with probability distributions for noise-resilient deep learning[J]. Applied Energy, 2025, 383: 125295. DOI: 10.1016/j.apenergy.2025.125295.
- **参考译题**：与概率分布对齐的抗噪物理约束深度学习风电功率预测
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：wind power forecasting; physics-constrained deep learning; wind turbine power curve; kernel density estimation; Jensen-Shannon divergence; LSTM
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Wind power plays a critical role in achieving carbon neutrality as one of the key renewable energy sources. However, accurate wind power forecasting is challenged by high-noise forecast wind speed data, compromising forecast accuracy and robustness. To address this issue, we propose theory-guided (physics-constrained) deep-learning wind power forecasting (TgDPF). TgDPF integrates the domain knowledge of wind power curves, which represent the probability distribution of wind power, with the deep learning model Long Short-Term Memory (LSTM). This integration ensures that the model's output aligns with the probability distribution of the wind power curve…
- **作者 Highlights（检索快照）**：Proposed TgDPF, combining wind power curve and LSTM for accurate, robust wind power forecasting in high-noise conditions; Ensured model differentiability via KDE, JS divergence, and thresholding to prevent gradient vanishing; Outperformed standard LSTM across 25 turbines under noise.
- **核心机制（粗读归纳）**：TgDPF 将风机功率曲线（功率的概率分布领域知识）通过 KDE、JS 散度与阈值化（避免梯度消失保持可微）嵌入 LSTM 训练，使输出分布对齐物理分布以抗高噪声风速（25 台机组噪声下优于标准 LSTM）。
- **机制借鉴与差异化启示**：提供“把物理关系写成概率分布对齐可微损失（KDE+JS 散度）”的范式：光伏可将 NWP 辐照与功率经验条件分布或功率曲线边界作为物理一致性约束加入 LLM 损失。
- **局限与日前迁移边界**：摘要与 Highlights 为检索节选（后半结论略截断）；风电功率曲线约束不能直接照搬到光伏，需换成辐照-功率包络/晴空边界；绿 OA 在 SSRN 未自动下载。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2025.125295)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #43 Renewable Energy｜Li T, Ai L, Yang Q, et al. Short-term wind power prediction based on multiscale …

- **完整题录**：Li T, Ai L, Yang Q, et al. Short-term wind power prediction based on multiscale numerical simulation coupled with deep learning[J]. Renewable Energy, 2025, 246: 122951. DOI: 10.1016/j.renene.2025.122951.
- **参考译题**：基于多尺度数值模拟与深度学习耦合的短期风电功率预测
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：short-term wind power forecasting; WRF model; computational fluid dynamics; wind speed forecasting; complex terrain; wind farms
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate wind power prediction is crucial for optimizing wind resource use and maintaining grid stability due to the uncertainty of wind energy. Currently, multiscale numerical simulation combining Weather Research and Forecasting (WRF) with Computational Fluid Dynamics (CFD) can achieve satisfactory prediction accuracy, but high computational costs and long processing times limit its real-time application. To address these challenges, this study presents an improved wind power prediction method that integrates multiscale numerical simulation coupled with deep learning to enhance both prediction accuracy and efficiency. This approach employs WRF for meteorological prediction, followed by a deep learning-based error correction strategy to refine wind speed predictions. Subseque…
- **核心机制（粗读归纳）**：WRF 气象预报 + 深度学习风速误差修正 + CFD 多尺度数值模拟与深度学习耦合预测短期风电，兼顾计算成本与实时性。
- **机制借鉴与差异化启示**：物理流场（CFD）与深度学习耦合说明高精度物理后处理成本极高；对我们启示是若引入物理修正应选轻量解析模型（晴空几何）而非重型 CFD。
- **局限与日前迁移边界**：风电复杂地形 WRF-CFD 链，计算昂贵；与光伏 LLM 距离较远。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.renene.2025.122951)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #49 IEEE Transactions on Sustainable Energy｜Zhao Y, Pan S, Chen Y, et al. Intraday wind power forecasting by ensemble of ove…

- **完整题录**：Zhao Y, Pan S, Chen Y, et al. Intraday wind power forecasting by ensemble of overlapping historical numerical weather predictions[J]. IEEE Transactions on Sustainable Energy, 2025, 16(2): 1315-1328. DOI: 10.1109/TSTE.2024.3521384.
- **参考译题**：集成重叠历史数值天气预报的日内风电功率预测
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：numerical weather prediction; spatio-temporal representation learning; multi-task learning; hard parameter sharing; wind farms; ultra-short-term forecasting
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > The numerical weather prediction (NWP) is crucial to improve intraday wind power forecasting (WPF) accuracy. However, conventional WPF methods relied solely on a latest reported single NWP, overlooking hidden information from sequentially reported multiple historical NWPs that are partially overlapped over time. Additionally, it's challenging to tackle intraday WPF as it involves both ultra-short-term and short-term horizons with different characteristics. Therefore, a novel spatio-temporal representation learning network is proposed for intraday WPF by ensemble of overlapping historical NWPs. Initially, an integrated mask-reconstruction representation learning pretraining strategy is employed to extract hidden representations of historical wind power measurements and overlapping historical NWPs, providing contextual information for the subsequent intraday WPF task. Then, the output laye…
- **核心机制（粗读归纳）**：集成多次顺序发布、时间部分重叠的历史 NWP（而非只用最新单次 NWP），通过掩码重建表示学习预训练提取历史功率与重叠 NWP 上下文，硬参数共享多任务学习平衡 5 风场多时效精度（含详细消融）。
- **机制借鉴与差异化启示**：【强相关证据】指出单次 NWP 信息不全、多次重叠 NWP 含隐藏上下文，并用“掩码重建预训练”表征 NWP-功率；对我们的启示：输入端可利用多 lead/历史滚动预报一致性特征（如预报修订幅度）评估 NWP 可信度并喂给门控，且掩码预训练可加强迁移。
- **局限与日前迁移边界**：日内风电多风场超短期+短期混合时效，依赖多期历史存档 NWP 数据量大；但“重叠预报集成与预训练”思想可移植。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1109/TSTE.2024.3521384)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #57 Applied Energy｜Tian Z, Chen Y, Wang G. Enhancing PV power forecasting accuracy through nonlinea…

- **完整题录**：Tian Z, Chen Y, Wang G. Enhancing PV power forecasting accuracy through nonlinear weather correction based on multi-task learning[J]. Applied Energy, 2025, 386: 125525. DOI: 10.1016/j.apenergy.2025.125525.
- **参考译题**：通过基于多任务学习的非线性天气校正提高光伏功率预测精度
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：short-term photovoltaic power forecasting; multi-task learning; dynamic loss weighting; error correction; meteorological parameters
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate short-term photovoltaic (PV) power forecasting is critical for optimizing energy management and maintaining grid stability within the rapidly growing renewable energy sector. However, the inherent high sensitivity of PV systems to varying weather conditions poses…
- **作者 Highlights（检索快照）**：Framework for multi-perspective weather utilization; Customized multi-task learning model to capture complex weather-PV interactions; Dynamic loss weighting; MLP-based weather correction with nonlinear interactions; Validated with PV data from Australia.
- **核心机制（粗读归纳）**：多视角天气利用框架：定制多任务学习捕捉复杂天气-PV 交互，动态损失权重平衡不同复杂度任务，MLP 非线性天气校正细化 PV 预测（澳洲真实数据验证）。
- **机制借鉴与差异化启示**：支持“主预测任务 + 天气理解辅助任务”的多任务学习并用动态权重平衡（DWA 思想），可提升 LLM 对气象协变量的表征而非只做端到端黑箱。
- **局限与日前迁移边界**：摘要正文仅获首两句，机制主要来自 Highlights；闭源未下 PDF。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2025.125525)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #59 Renewable Energy｜Yang M, Jiang Y, Zhang W, et al. Short-term interval prediction strategy of phot…

- **完整题录**：Yang M, Jiang Y, Zhang W, et al. Short-term interval prediction strategy of photovoltaic power based on meteorological reconstruction with spatiotemporal correlation and multi-factor interval constraints[J]. Renewable Energy, 2024, 237: 121834. DOI: 10.1016/j.renene.2024.121834.
- **参考译题**：基于时空相关气象重构与多因子区间约束的光伏短期区间预测策略
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：short-term photovoltaic power prediction; interval prediction; spatio-temporal correlation; numerical weather prediction; photovoltaic power forecasting
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Short-term photovoltaic (PV) power interval prediction provides a basis for day-ahead power dispatching and generation planning. However, the current gridded numerical weather prediction (NWP) has poor matching in specific PV stations, and the lack of consideration of PV power mutation characteristics and historical correlation in interval prediction, which further limit the improvement of PV power prediction accuracy. In this regard, this paper proposes a novel short-term interval prediction strategy for PV power. Based on the second-order extended hidden Markov model (HMM), the key meteorological elements of the PV station with poor matching are reconstructed. In the interval prediction, the trend mutation and historical correlation characteristics of the PV sequence are ful…
- **核心机制（粗读归纳）**：指出网格化 NWP 与特定光伏站点匹配差；用二阶扩展隐马尔可夫模型（HMM）重构站点匹配不佳的关键气象要素，区间预测中考虑功率突变与历史相关性及多因子区间约束。
- **机制借鉴与差异化启示**：印证主文献直接用 open-meteo 格点气象序列存在“格点-区域电站匹配误差”；我们的情景门控把气象输入视为“有噪声的预报”而非真值物理输入是合理定位。
- **局限与日前迁移边界**：短期区间预测，风电/光伏中该篇为光伏；摘要节选（闭源未下）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.renene.2024.121834)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #64 Renewable Energy｜Li H, Wu W, Chen W, et al. RTI-Net: Physics-informed deep learning for photovolt…

- **完整题录**：Li H, Wu W, Chen W, et al. RTI-Net: Physics-informed deep learning for photovoltaic power forecasting[J]. Renewable Energy, 2026, 256: 124152. DOI: 10.1016/j.renene.2025.124152.
- **参考译题**：RTI-Net：面向光伏功率预测的物理信息深度学习
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：photovoltaic power forecasting; sky image analysis; solar radiation transmission; cloud attenuation; physics-informed deep learning; multi-scale pooling
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > This paper introduces a novel deep learning approach for photovoltaic (PV) power generation forecasting that leverages sky images by incorporating the physical principles of solar radiation transmission. Unlike conventional methods that treat images as black-box inputs, the proposed model calculates a Radiation Transmission Index (RTI) between multi-scale pooled images and original images…
- **作者 Highlights（检索快照）**：Physics-informed feature quantifies solar radiation loss from clouds; Attention model fuses cloud information from different spatial scales; Reduces RMSE/MAE by over 16%; Excels under rapidly changing cloud conditions.
- **核心机制（粗读归纳）**：RTI-Net 引入太阳辐射传输物理：在多尺度池化图像与原图间计算 Radiation Transmission Index (RTI) 量化云致辐射衰减，注意力融合不同空间尺度云信息，RMSE/MAE 降低超 16%，在快速变化云况下更优且可解释因果。
- **机制借鉴与差异化启示**：物理指数（辐射透过率 RTI）比直接喂图像黑箱更能跨尺度泛化；类比到主文献纯气象输入：把协变量组合成具有物理意义的“衰减/透过率特征”（如辐照比值、DHI/DNI 扩散比）比直接拼原始辐射列更物理可解释！
- **局限与日前迁移边界**：依赖天空图像计算 RTI；我们可用 NWP 辐照分量构造“扩散比/直射占比”类物理派生量替代，需明确这是类比迁移而非原式 RTI。摘要节选+Highlights（闭源未下）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.renene.2025.124152)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #65 Renewable Energy｜Lyu J, Zhu G, He C. Data-driven short-term photovoltaic power forecasting under …

- **完整题录**：Lyu J, Zhu G, He C. Data-driven short-term photovoltaic power forecasting under extreme weather conditions using GRU-KAN model[J]. Renewable Energy, 2026, 257: 124756. DOI: 10.1016/j.renene.2025.124756.
- **参考译题**：基于 GRU-KAN 模型的极端天气条件下数据驱动短期光伏功率预测
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：short-term photovoltaic power forecasting; extreme weather conditions; similar day selection; limited training data; power system security
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > The increasing frequency of extreme weather events can significantly reduce PV generation, threatening the security of the power system. To address this issue, this study proposes a data-driven short-term PV forecasting framework based on GRU-KAN model to enhance forecasting accuracy. First, historical PV data are preprocessed and key meteorological factors are extracted via Grey Relational Analysis. Second, normal weather conditions are clustered into sunny, cloudy, and overcast categories using K-Means++. Third, a data-driven method is used to identify extreme weather conditions characterized by limited data, and a similar-day selection method is employed to construct high-quality training sets. Fourth, a GRU-KAN model which integrates temporal mode…
- **核心机制（粗读归纳）**：极端天气短期光伏 GRU-KAN：灰色关联分析 GRA 提取关键气象因子，K-Means++ 把正常天气聚为晴/多云/阴，数据驱动识别小样本极端天气并用相似日选择构造高质量训练集，再输入 GRU-KAN。
- **机制借鉴与差异化启示**：GRA 特征筛选 + 天气聚类 + 相似日训练集构建适合小样本极端天气，思路与 #35 天气分型相互印证；极端天气稀缺时用相似日重加权训练集是实用策略。
- **局限与日前迁移边界**：GRU-KAN 非 LLM；相似日筛选若基于测试日未来真值相似度会泄漏，只能用天气预报相似度；摘要节选（闭源未下）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.renene.2025.124756)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

## 主题四：自相关/超前滞后与连续条件随机场（2 篇）

### #47 IEEE Transactions on Power Systems｜Li M, Yang M, Yu Y, et al. Short-term wind power forecast based on continuous co…

- **完整题录**：Li M, Yang M, Yu Y, et al. Short-term wind power forecast based on continuous conditional random field[J]. IEEE Transactions on Power Systems, 2024, 39(1): 2185-2197. DOI: 10.1109/TPWRS.2023.3270662.
- **参考译题**：基于连续条件随机场的短期风电功率预测
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：short-term wind power forecasting; bidirectional LSTM; Gaussian kernel; temporal autocorrelation; numerical weather prediction; mean-field theory
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > The randomness and volatility of wind power severely challenge the safety and economy of power grids. Most short-term forecasting models exclusively concentrate on the correlation of numerical weather prediction (NWP) with wind power, while ignoring the temporal autocorrelation of wind power. To take both of them into consideration, this paper proposes a continuous conditional random field (CCRF) model integrated with the bidirectional LSTM (Bi-LSTM) and Gaussian Kernels (GKs). Firstly, through establishing the weather research and forecasting model, NWP data of high temporal-spatial resolution are generated as the input features of forecasting model. Secondly, Bi-LSTM is employed as the unary potential function to construct the non-linear relationship of the feature sequence with the wind power sequence, and the pre-defined two GKs are supplemented as the pairwise potential function to …
- **核心机制（粗读归纳）**：连续条件随机场 CCRF：Bi-LSTM 作一元势建模 NWP 特征与功率非线性映射，两个高斯核作二元势学习功率序列间交互（时间自相关），用平均场理论训练避免复杂梯度推导。
- **机制借鉴与差异化启示**：提醒我们：主文献把未来段功率补 0 后忽略了“功率序列自身连续自相关平滑性”（一元 NWP 势 vs 二元自相关势分离）。我们可用历史功率周期轮廓/连续时间一致性先验替代简单补零。
- **局限与日前迁移边界**：风电短期超短期自回归/连续 CRF 框架，非 LLM；WRF 生成高时空分辨率 NWP 增加计算负担。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1109/TPWRS.2023.3270662)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #67 Applied Energy｜Zhu N, Wang Y, Yuan K, et al. GGNet: A novel graph structure for power forecasti…

- **完整题录**：Zhu N, Wang Y, Yuan K, et al. GGNet: A novel graph structure for power forecasting in renewable power plants considering temporal lead-lag correlations[J]. Applied Energy, 2024, 364: 123194. DOI: 10.1016/j.apenergy.2024.123194.
- **参考译题**：GGNet：考虑时间超前—滞后相关性的新能源电站功率预测新型图结构
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：power output prediction; renewable power plants; lead-lag correlation; dynamic graph structure; graph neural networks; dynamic adjacency matrix
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Power forecast for each renewable power plant (RPP) in the renewable energy clusters is essential. Though existing graph neural networks (GNN)-based models achieve satisfactory prediction performance by capturing dependencies among distinct RPPs, the static graph structure employed in these models ignores crucial lead-lag correlations among RPPs, resulting from the time difference of the air flow at spatially…
- **作者 Highlights（检索快照）**：Dynamic graph structure clarifies lead-lag power correlation of renewable plants; Memory cell makes adjacency matrix among plants learnable; Graph attention network improves forecast accuracy.
- **核心机制（粗读归纳）**：GGNet 针对新能源集群内各电站功率间因气流空间传播产生的超前-滞后相关（lead-lag），用带记忆单元的可学习动态邻接矩阵替代静态图，GAT 提升预测精度。
- **机制借鉴与差异化启示**：【相关机制证据】明确“静态图/固定关系忽略 lead-lag 超前滞后相关”并学习动态超前滞后权重——支持我们在单站内部“未来气象-历史/未来出力响应”交互中引入相对时延偏置与动态滞后权重，而非固定同步相关。
- **局限与日前迁移边界**：考虑的是不同电站之间的气流传播 lead-lag，非单站气象-出力相位滞后；超短期/短期图模型；闭源未下。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2024.123194)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

## 主题五：概率与非交叉分位数预测（1 篇）

### #52 Applied Energy｜Chen Y, Xiao J W, Wang Y W, et al. Non-crossing quantile probabilistic forecasti…

- **完整题录**：Chen Y, Xiao J W, Wang Y W, et al. Non-crossing quantile probabilistic forecasting of cluster wind power considering spatio-temporal correlation[J]. Applied Energy, 2025, 377: 124356. DOI: 10.1016/j.apenergy.2024.124356.
- **参考译题**：考虑时空相关性的集群风电非交叉分位数概率预测
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：wind power forecasting; probabilistic forecasting; quantile regression; spatio-temporal correlation; wind farm clusters; multi-horizon forecasting
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Probabilistic forecasting plays an important role in the safety, stability and operation of power system. The traditional quantile regression method of non-parametric probability forecasting has the problem of crossing-quantile. Besides, current neural network methods for wind farm cluster power forecasti…
- **作者 Highlights（检索快照）**：Improved multi-step probabilistic forecasting module; Spatio-temporal correlation between wind farms considered; Spatial pattern attention based on CNN and Attention; Cluster forecasting model based on multitask learning.
- **核心机制（粗读归纳）**：考虑风场间时空相关性，用 CNN+Attention 空间模式注意力、多任务学习和改进多步概率模块做集群风电非交叉分位数预测。
- **机制借鉴与差异化启示**：非交叉分位数联合损失与多任务共享机制可作未来概率扩展参考。
- **局限与日前迁移边界**：摘要为节选（闭源未下）；概率预测非本阶段主指标。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2024.124356)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

## 主题六：分解-贝叶斯优化-误差校正组合模型（1 篇）

### #58 Applied Energy｜Chen J, Peng T, Qian S, et al. An error-corrected deep Autoformer model via Baye…

- **完整题录**：Chen J, Peng T, Qian S, et al. An error-corrected deep Autoformer model via Bayesian optimization algorithm and secondary decomposition for photovoltaic power prediction[J]. Applied Energy, 2025, 377: 124738. DOI: 10.1016/j.apenergy.2024.124738.
- **参考译题**：基于贝叶斯优化与二次分解的误差校正深度 Autoformer 光伏功率预测
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：photovoltaic power forecasting; Autoformer; Bayesian optimization; empirical mode decomposition; variational mode decomposition; sample entropy
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate PV power prediction is crucial for stable grid operation and rational dispatch. However, due to the instability of PV power generation, PV power prediction still has great challenges. Therefore, an Autoformer model based on secondary decomposition, Bayesian optimization and error correction for PV power prediction. In order to reduce the complexity of the data and fully extract the features, two decompos…
- **作者 Highlights（检索快照）**：ESVD-BOA-Autoformer-EC model; New secondary decomposition method; BOA optimizes Autoformer hyperparameters; Error correction applied to improve accuracy.
- **核心机制（粗读归纳）**：ESVD-BOA-Autoformer-EC：二次信号分解降低复杂度，贝叶斯优化搜 Autoformer 超参，外加误差校正模块（ESVD 特征关键词）。
- **机制借鉴与差异化启示**：说明 Autoformer 类分解模型配合误差校正在光伏仍是常见组合基线，可作对比方法之一但非机制创新来源。
- **局限与日前迁移边界**：组合重型模型，超短期/短期；摘要节选+Highlights（闭源未下）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2024.124738)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

## 主题七：时空图神经网络与多场站联合预测（5 篇）

### #50 IEEE Transactions on Sustainable Energy｜Liu G, Zhang Y, Zhang P, et al. Spatiotemporal graph contrastive learning for wi…

- **完整题录**：Liu G, Zhang Y, Zhang P, et al. Spatiotemporal graph contrastive learning for wind power forecasting[J]. IEEE Transactions on Sustainable Energy, 2025, 16(3): 1889-1902. DOI: 10.1109/TSTE.2025.3540541.
- **参考译题**：面向风电功率预测的时空图对比学习
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：wind power forecasting; graph convolutional networks; adaptive graph construction; data augmentation; noisy data robustness; missing data
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate and robust wind power forecasting plays a crucial role in ensuring the safety and stability of the power system. Hybrid spatiotemporal forecasting models based on graph convolutional networks have received widespread attention due to their advantages in spatial feature extraction. However, these methods are susceptible to the quality of the generated graph due to data noise and missing issues, resulting in suboptimal performance. In this paper, we propose a hybrid deep learning model based on spatiotemporal graph contrastive learning to address the above issues. Specifically, the model's encoder combines an adaptive graph convolutional network with LSTM to capture fine-grained spatiotemporal dependencies. To enhance the robustness of the encoder against data noise, we apply feature-level and topology-level data augmentation techniques to the model's input and design two contrast…
- **核心机制（粗读归纳）**：自适应 GCN+LSTM 编码器，对输入做特征级与拓扑级数据增强，设计时间维与空间维两个对比学习辅助任务增强抗噪与抗缺失能力，静态图融合可学习参数矩阵。
- **机制借鉴与差异化启示**：对比学习辅助任务提高编码器对噪声/缺失的鲁棒性——可借鉴为 LLM 重编程表示的正则（尤其新建场站数据缺失时）。
- **局限与日前迁移边界**：多风场时空图风电超短期，非 LLM；空间图拓扑需要多站数据。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1109/TSTE.2025.3540541)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #53 Wind Energy Science｜Daenens S, Verstraeten T, Daems P J, et al. Spatio-temporal graph neural network…

- **完整题录**：Daenens S, Verstraeten T, Daems P J, et al. Spatio-temporal graph neural networks for power prediction in offshore wind farms using SCADA data[J]. Wind Energy Science, 2025, 10(6): 1137-1152. DOI: 10.5194/wes-10-1137-2025.
- **参考译题**：基于 SCADA 数据的海上风电场功率预测时空图神经网络
- **期刊层级核查**：ESCI 且最新 JCR Q3（非 SCIE 二区以上）（tier_pass=`False`）
- **关键词**：offshore wind farms; wind turbine power prediction; spatio-temporal graph neural networks; SCADA data; wake effects; energy ratio
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > This paper introduces a novel model for predicting wind turbine power output in a wind farm at a high temporal resolution of 30 s. The wind farm is represented as a graph, with graph neural networks (GNNs) used to aggregate selected input features from neighboring turbines. A temporal component is introduced by feeding a time series of input features into the graph, processed through a long short-term memory (LSTM) network before being passed to the GNN. Our model is integrated into a normal behavior model (NBM) framework for analyzing power loss events in wind farms. The results show that both the spatial and the spatio-temporal GNN models outperform traditional data-driven power curve methods, achieving reductions in the mean absolute error (MAE) of approximately 22.6 % and 30.3 %, respectively, and in the mean absolute percentage error (MAPE) of around 20.7 % and 30.5 %, respectively.…
- **核心机制（粗读归纳）**：30 秒高分辨率海上 SCADA：LSTM 处理历史序列后输入 GNN 聚合邻机特征做时空预测与正常行为模型（NBM）功率损失事件分析；时空 GNN 相比功率曲线 MAE 降约 30.3%，未检出功率损失率从 12.6% 降到 0.02%。
- **机制借鉴与差异化启示**：【期刊层级不达标】该刊 Wind Energy Science 属 ESCI 且最新 JCR Q3，按用户“SCI 二区及以上”不计入核心证据，仅保留笔记备查。其“正常行为模型基线残差用于异常/降额检测”思路有趣但非日前 LLM 主线。
- **局限与日前迁移边界**：ESCI/JCR Q3 不达标；30 秒 SCADA 机组级超短期异常检测，与日前区域功率差异极大；PDF 已下载未读。
- **本地 PDF**：已下载并校验完整（1.81 MB，`projects/llm_power_forecast/literature/papers/id53_daenens.pdf`，本次粗读**未读取**）

### #54 Applied Energy｜Yang Y, Liu Y, Zhang Y, et al. DEST-GNN: A double-explored spatio-temporal graph…

- **完整题录**：Yang Y, Liu Y, Zhang Y, et al. DEST-GNN: A double-explored spatio-temporal graph neural network for multi-site intra-hour PV power forecasting[J]. Applied Energy, 2025, 378: 124744. DOI: 10.1016/j.apenergy.2024.124744.
- **参考译题**：DEST-GNN：用于多站点小时内光伏功率预测的双重探索时空图神经网络
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：photovoltaic power forecasting; spatio-temporal correlation; graph neural networks; spatio-temporal attention; adaptive graph convolutional network; temporal convolutional network
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate forecasting of photovoltaic (PV) power is crucial for real-time grid balancing and storage system optimization. However, due to the intermittent and fluctuating nature of PV power generation, achieving accurate PV power forecasting remains a challenge. In this paper, we propose a novel approach for multi-site intra-hour PV power forecasting. Different from current work which predicts the power of each PV station independently, we predict…
- **作者 Highlights（检索快照）**：DEST-GNN captures spatio-temporal correlations for multi-site PV power forecasting; Leveraged sparse spatio-temporal attention and adaptive GCN; MAEs of 0.49 and 0.42 for Alabama and California datasets.
- **核心机制（粗读归纳）**：DEST-GNN 用稀疏时空注意力+自适应 GCN 双重探索时空相关性做多站点小时内光伏功率预测（阿拉巴马/加州数据 MAE 0.49/0.42）。
- **机制借鉴与差异化启示**：稀疏时空注意力抑制无关长程依赖噪声的思想可用于我们的局部协变量窗口交互。
- **局限与日前迁移边界**：小时内（intra-hour）超短期光伏，多站点独立预测改联合预测；与 LLM 无关；摘要节选（闭源未下）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.apenergy.2024.124744)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #62 IEEE Transactions on Power Systems｜Lin F, Zhang Y, Zhao H, et al. Short-term probabilistic forecasting for regional…

- **完整题录**：Lin F, Zhang Y, Zhao H, et al. Short-term probabilistic forecasting for regional PV power based on convolutional graph neural network and parameter transferring[J]. IEEE Transactions on Power Systems, 2025, 40(3): 2724-2736. DOI: 10.1109/TPWRS.2024.3503288.
- **参考译题**：基于卷积图神经网络与参数传递的区域光伏功率短期概率预测
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：photovoltaic power plants; graph convolutional networks; directed graphs; end-to-end deep learning; overfitting avoidance
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > This paper proposes a novel end-to-end deep learning model for short-term probabilistic regional PV power forecasting. This model is of two-tier local-global structure. In the local tier, a dynamic spatial convolutional graph neural network utilizing directed-graph model is built to learn high-level representations for PV plants. In the global tier, a dynamic graph pooling method is proposed, through which local representations of PV plants are aggregated into global representations and then mapped to probabilistic regional PV power forecasts. To avoid overfitting, this paper also proposes a new training strategy based on the parameter-based transfer learning. Experimental results on the public realistic data verify that the proposed end-to-end model can provide high-quality and reliable short-term probabilistic regional PV power forecasts.
- **核心机制（粗读归纳）**：区域光伏短期概率预测两层 local-global 结构：局部有向图动态空间图卷积提场站表示，全局动态图池化聚合为区域表示映射区间概率；用基于参数的迁移学习训练策略避免过拟合。
- **机制借鉴与差异化启示**：参数迁移防过拟合与局部-全局聚合思路可参考；有向图思想与风/云移动方向类似。
- **局限与日前迁移边界**：短期区域多站概率预测，非 LLM；闭源未下（摘要 OpenAlex 完整）。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1109/TPWRS.2024.3503288)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

### #66 Renewable Energy｜Hasnat M A, Asadi S, Alemazkoor N. A graph attention network framework for gener…

- **完整题录**：Hasnat M A, Asadi S, Alemazkoor N. A graph attention network framework for generalized-horizon multi-plant solar power generation forecasting using heterogeneous data[J]. Renewable Energy, 2025, 243: 122520. DOI: 10.1016/j.renene.2025.122520.
- **参考译题**：基于异构数据的广义预测时域多场站太阳能发电图注意力网络预测框架
- **期刊层级核查**：SCIE 中科院1区 / JCR Q1（tier_pass=`True`）
- **关键词**：photovoltaic power forecasting; photovoltaic power plants; graph attention networks; data heterogeneity; spatio-temporal correlation; grid integration of solar power
- **摘要依据**：来源 `web_search 摘要快照节选 + Highlights`；完整摘要=`False`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > Accurate forecasting of solar power output from multiple photovoltaic plants simultaneously for different time horizons is crucial for their large-scale integration into the electric grid. Forecasting strategies for PV output power significantly vary depending on the forecasting horizons, quality, variety, resolution of data, and fields of application…
- **作者 Highlights（检索快照）**：Analyzes dependency of PV forecasting on weather data for various horizons; Unifies multi-horizon forecasting with heterogeneous data; GAT-based generalized-horizon forecasting technique.
- **核心机制（粗读归纳）**：图注意力网络 GAT 框架统一多预测时域与异构数据做多场站太阳能预测，分析不同预测时域对天气数据的依赖程度。
- **机制借鉴与差异化启示**：“不同预测时域对天气数据依赖不同”提醒我们：未来第 1 小时与第 24 小时对历史惯性与 NWP 的依赖权重应不同（主文献门控/交互按位置共享或简单全局权重会忽略这点）。
- **局限与日前迁移边界**：摘要正文首句+Highlights，多站异构图模型；闭源未下。
- **PDF 下载状态**：未下载。原因：未找到脚本可直接下载的非闭源 PDF 直链
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.renene.2025.122520)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

## 主题八：天空图像视觉 Transformer 路线（1 篇）

### #60 Solar Energy｜Xu S, Zhang R, Ma H, et al. On vision transformer for ultra-short-term forecasti…

- **完整题录**：Xu S, Zhang R, Ma H, et al. On vision transformer for ultra-short-term forecasting of photovoltaic generation using sky images[J]. Solar Energy, 2024, 267: 112203. DOI: 10.1016/j.solener.2023.112203.
- **参考译题**：利用天空图像进行光伏发电超短期预测的视觉 Transformer 研究
- **期刊层级核查**：SCIE JCR Q1（部分年份Q2）/ 中科院2区（tier_pass=`True`）
- **关键词**：photovoltaic power forecasting; ultra-short-term forecasting; vision transformer; cloud-based monitoring; multilayer perceptron; cloud dynamics
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > An accurate photovoltaic (PV) generation forecasting is important for grid scheduling and dispatching. However, ultra-short-term PV generation forecasting is rather challenging because weather conditions may change significantly in a short time period largely due to the dynamics and movement of clouds above a solar PV farm. For monitoring clouds above the solar PV farm, ground-based whole-sky cameras (Sky-Imagers) have been installed. This paper develops a novel cloud image-based ultra-short-term forecasting framework. Within the framework, an integration of the Vision Transformer (ViT) model and the Gated Recurrent Unit (GRU) encoder is designed for the high-dimensional latent feature analysis. A Multi-Layer Perception (MLP) is employed to generate the one-step-ahead PV generation forecasting. Numeric experiments are conducted using real-world solar PV datasets. The results show that th…
- **核心机制（粗读归纳）**：地基全天空相机图像输入，ViT 提取云图像特征+GRU 编码器做高维隐特征时序建模，MLP 输出单步超短期 PV 预测，优于多个基线。
- **机制借鉴与差异化启示**：ViT+GRU 是视觉云监测标准路线；日前业务无未来实拍云图，故图像路线只作非文本多模态背景参考（对比 CiK 的文本上下文路线）。
- **局限与日前迁移边界**：超短期一步预测，依赖实时地基天空相机；Solar Energy 满足 SCI 二区（中科院2区/JCR Q1）但 OA PDF 在 SD 被 403 拦截未下，留链接给用户。
- **PDF 下载状态**：未下载。原因：曾尝试官方候选 PDF 直链但未返回有效 PDF（或返回 HTML 登录/预览页），已停止重试
- **手动下载网址**：[打开链接 1](https://doi.org/10.1016/j.solener.2023.112203)；[打开链接 2](https://www.sciencedirect.com/science/article/pii/S0038092X2300837X/pdf)（完整地址见目录 JSON 与《阅读笔记索引与下载清单_cn.md》）

## 主题九：单站到多站范式综述（1 篇）

### #41 Applied Energy｜Verdone A, Panella M, De Santis E, et al. A review of solar and wind energy fore…

- **完整题录**：Verdone A, Panella M, De Santis E, et al. A review of solar and wind energy forecasting: From single-site to multi-site paradigm[J]. Applied Energy, 2025, 392: 126016. DOI: 10.1016/j.apenergy.2025.126016.
- **参考译题**：太阳能与风能预测综述：从单站点范式到多站点范式
- **期刊层级核查**：SCIE 中科院1区Top / JCR Q1（tier_pass=`True`）
- **关键词**：photovoltaic power forecasting; wind power forecasting; spatiotemporal prediction; renewable energy forecasting; machine learning; deep learning
- **摘要依据**：来源 `OpenAlex abstract_inverted_index`；完整摘要=`True`（False 表示检索快照节选或据 Highlights 整理，未伪装为全文摘要）
  > The energy sector is undergoing a radical transformation towards an electricity generation system composed mainly of renewable energy sources . Although they offer several advantages compared to fossil fuels (such as scarcity and import-dependency), their stochastic nature makes them unreliable without an adequate storage system. Since electrical networks are characterized by complex dynamics, numerous methods for predicting renewable electricity production have been developed over the years. Among them, machine learning and deep learning methods in this field can be considered successful tools. In this review, we offer an overview of the methodologies applied to the task of renewable energy source forecasting, focusing on solar and wind. We classified methods depending on the number of sites and spatio-temporal information involved in the prediction. Recent research has demonstrated how…
- **核心机制（粗读归纳）**：综述太阳能与风能预测从单站点到多站点范式演进，按站点数与时空信息分类方法，整理各实验数据集与统一基准对比的困难。
- **机制借鉴与差异化启示**：强调多站时空信息利用与实验协议统一；印证主文献实验指标与基线公平性对比存在不足，支持我们在协议与基线设计上更规范。
- **局限与日前迁移边界**：综述本身不提供单一可复现新模型。
- **本地 PDF**：已下载并校验完整（3.02 MB，`projects/llm_power_forecast/literature/papers/id41_verdone.pdf`，本次粗读**未读取**）

