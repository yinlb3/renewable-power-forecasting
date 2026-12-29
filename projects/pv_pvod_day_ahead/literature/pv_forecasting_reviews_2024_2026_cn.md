# 引用 PVOD、涉及 NWP 且发表于中科院 1/2 区期刊的候选论文

以下 6 篇引用 PVOD、摘要涉及 NWP/numerical weather，并发表于中科院 2025 年 3 月升级版的 1 区或 2 区期刊。引用数为 OpenAlex 2026-12-22 快照；“引用 PVOD”不等于已经核实使用了 PVOD 数据。

| 年 | 引用 | 论文 | 期刊 | 中科院分区（2025） |
|---|---:|---|---|---|
| 2024 | 126 | Tao，PTFNet：日前光伏功率预测 | Applied Energy | 工程技术 **1 区 Top** |
| 2023/24 | 55 | Yang，STLAN：日前光伏预测 | IEEE Trans. Sustainable Energy | 工程技术 **1 区 Top** |
| 2022/23 | 44 | Yang，Kleissl：面向电网运营商的 ensemble NWP 汇总 | International Journal of Forecasting | 经济学 **2 区** |
| 2025 | 32 | Liu，CDG：修正 NWP+域泛化日前预测 | Energy and Buildings | 工程技术 **2 区 Top** |
| 2025 | 21 | Unified Fourier Graph + Corrected NWP，多站超短期预测 | IEEE Trans. Smart Grid | 工程技术 **1 区 Top** |
| 2026 | 12 | Zhang，Cross-Unet（NC 2026） | Nature Communications | 综合性 **1 区 Top** |

## 1. Tao et al. 2024 — PTFNet

**原题**：Operational day-ahead photovoltaic power forecasting based on transformer variant  
**作者**：Kejun Tao, Jinghao Zhao, Ye Tao, Qingqing Qi, Yajun Tian  
**出处**：*Applied Energy* 373 (2024) 123825  
**DOI/链接**：[10.1016/j.apenergy.2024.123825](https://doi.org/10.1016/j.apenergy.2024.123825)  
**关键词（译）**：光伏功率预测；数值天气预报（NWP）；数据增强；Transformer；
业务化预测。

**摘要（译）**：光伏渗透率提高后，需要按真实业务的时间和精度要求设计多步预测，
降低并网不确定性。本文提出一种新的数据增强方法和 **PTFNet（并行时序特征
信息提取网络）**：把站点信息和未来时序信息纳入物理建模中间变量，输入历史
实测数据和 NWP；模型并行提取时序依赖与特征间依赖，再做融合。它输出 15 min
分辨率的 24、36、40 h 预测，并于 10 个典型长期预测模型比较；在 PVOD 的
station01、station08 上结果最优，最后取 40 h 预测中的最后 24 h 作为向电网
提交的结果并做后处理，后处理预测在原文所有评价指标上最好。

**备注**：训练/验证/测试写为 7:1:2，但没有说明是否按时间顺序；无公开代码。

## 2. Yang et al. 2024 — STLAN

**原题**：Day-Ahead PV Power Forecasting Model Based on Fine-Grained Temporal Attention and Cloud-Coverage Spatial Attention  
**作者**：Jing Yang, Hui He, Xuemeng Zhao, Jue Wang, Tiechui Yao, Haizhou Cao, Meng Wan  
**出处**：*IEEE Transactions on Sustainable Energy* 15(2), 2024（在线 2023-10）  
**DOI/链接**：[10.1109/TSTE.2023.3326887](https://doi.org/10.1109/TSTE.2023.3326887)  
**关键词（译）**：云覆盖空间注意力；日前光伏功率预测；细粒度时序注意力；
相似序列注意力得分。

**摘要（译）**：光伏并网规模增大后，需要更好刻画气象因素造成的出力不确定性。
针对传统相似日方法依赖人工提取历史功率和云运动特征、粒度粗且低效的问题，
本文改进 Transformer 的注意力打分，构建编码器—解码器的端到端预测框架，
提出细粒度时序注意力和云覆盖空间注意力：前者自动定位并利用预测时段的历史
相似功率序列，后者自动匹配邻居站的相似功率序列。真实光伏数据上的实验显示，
相对基线模型，RMSE 平均降低 21.34%。

**备注**：原文称“15 个候选站、50 km 内 6 个邻居站”，与公开 PVOD v5 的
10 站不一致，数据范围仍待确认。

## 3. Yang & Kleissl 2023 — ensemble NWP 汇总

**原题**：Summarizing ensemble NWP forecasts for grid operators: Consistency, elicitability, and economic value  
**作者**：Dazhi Yang, Jan P. Kleissl  
**出处**：*International Journal of Forecasting* 39(4), 1640–1654 (2023；在线 2022)  
**DOI/链接**：[10.1016/j.ijforecast.2022.08.002](https://doi.org/10.1016/j.ijforecast.2022.08.002)  
**关键词（译）**：一致性；集合 NWP；ECMWF；经济价值；惩罚函数；电网集成；
集合预报；太阳辐照度预测；评分函数。

**摘要（译）**：电网运营商会在事前指定评分函数，因此从预报概率分布中提取的
“最优点预报”应当是满足严格一致性要求的可诱导泛函。本文利用 ECMWF 的集合
预报系统给出的太阳辐照度预报，在大量数据上检验一致性、可诱导性等统计理论，
并考察从集合预报中提取点预报的经济价值。结果显示，无论选择何种评分函数，
从集合提取的最优点预报始终比 best-guess 预报更准确。

**备注**：这是太阳能辐照度预报的统计方法论文，不是直接的 PV 功率预测；
“引用 PVOD”不等于使用 PVOD 数据。

## 4. Liu et al. 2025 — CDG

**原题**：Day-ahead photovoltaic power forecasting based on corrected numeric weather prediction and domain generalization  
**作者**：Manlu Liu, Zefeng Lai, Yi Fang, Qiang Ling  
**出处**：*Energy and Buildings* 329 (2025) 115212  
**DOI/链接**：[10.1016/j.enbuild.2024.115212](https://doi.org/10.1016/j.enbuild.2024.115212)  
**关键词（译）**：光伏功率预测；迁移学习；域泛化；NWP 修正。

**摘要（译）**：日前 PV 预测通常依赖 NWP，但 NWP 与本地观测（LMD）差异明显，
且季节变化使 PV 出力变化大。本文提出结合 NWP 修正与域泛化的预测方法：
用解耦的季节表征学习季节和局地天气变化，对 LMD 和 NWP 分别做季节编码与
波动编码；设计 NWP 损失衡量 NWP 与 LMD 局地波动的一致性，并构造 NWP 修正
以降低 NWP 误差对功率预测的影响；还将历史训练数据划分成多个域，用跨域
损失学习季节不变表示，以缓解季节分布漂移。作者在公开数据集上验证其方法更优。

**备注**：使用 PVOD 6 站（00/01/02/04/07/08）；切分为 train<2019-04-01、
val=2019-04、test≥2019-05-01；W=14 天历史 LMD/NWP → 次日 96 步；无公开代码。

## 5. Zhang et al. 2025 — Unified Fourier Graph + Corrected NWP

**原题**：Unified Fourier Graph-Based Spatiotemporal Learning and Corrected NWP for Multi-Site Ultra-Short Term Photovoltaic Power Forecasting  
**作者**：Chunyu Zhang, Xueqian Fu, Zhengshuo Li, Nanpeng Yu, Youmin M. Zhang, Haitong Gu  
**出处**：*IEEE Transactions on Smart Grid* (2025)  
**DOI/链接**：[10.1109/TSG.2025.3628129](https://doi.org/10.1109/TSG.2025.3628129)  
**关键词（译）**：光伏功率预测；超短期预测；高分辨率天气数据；时空依赖；
能源调度。

**摘要（译）**：多站点超短期 PV 功率预测对电网稳定和能源管理很重要。针对气象
数据分辨率粗和时空依赖建模不足，本文提出结合偏差校正的高分辨率天气数据与
自适应傅里叶图神经网络（PV-AFGNN）的框架：用 GRU 编码器—解码器结合本地
气象数据修正 NWP，生成站点特有的输入，再由 PV-AFGNN 在傅里叶域建模相关性。
作者称在真实多站点光伏数据上一致优于现有基准。

## 6. Zhang et al. 2026 — Cross-Unet（Nature Communications）

**原题**：Rethinking the use of deep learning methods for photovoltaic power forecasting  
**作者**：Yujia Zhang, Yuzhou Zhang, Zhixiang Dai, Rita Zhang  
**出处**：*Nature Communications* 17, 7613 (2026)  
**DOI/链接**：[10.1038/s41467-026-73817-3](https://doi.org/10.1038/s41467-026-73817-3)  
**关键词（译）**：光伏功率预测；Transformer 预测；编码器—解码器架构；通道
注意力；数值天气预报；卫星反演辐照度；电网调度；能源交易；天气不确定性。

**摘要（译）**：光伏功率预测受天气不确定性和“历史观测+前瞻预报”融合困难
制约。本文重新评估现有深度时序架构，指在同时有天气预报和历史数据时，完整
编码器—解码器与通道依赖建模很重要，并提出跨时间注意力网络 **Cross-Unet**：
多尺度时序编码、相关性感知通道注意力和分层交叉注意力解码，用于融合历史
发电数据与天气预报。论文在北方四座公用事业级 PV 电站和澳大利亚中部一座
聚合电站上，使用三类前瞻输入（NWP、卫星反演辐照度、AI 天气预报），覆盖
5 个站点、5 个预测时域（4 h 至 7 d）和 3 种来源；称多数设置下优于 10 个
深度学习 baseline 和传统运行基准。

**备注**：使用 PVOD 4 站。2026-12-23 全文与官网核对：正文明确写所选站
为原始站号 **0, 4, 7, 8**（`originally labeled 0, 4, 7, and 8`），S-1 至
S-4 依次对应 `station00/04/07/08`（与 Table 1 经纬度、容量一致）；官方
仓库 `S-2.csv` 内容为 station01 属官方文件名标签错位，统一协议适配直接
按站号选取即可，不再是阻塞项。NWP 只是三种前瞻输入之一，不能称为纯
NWP 单源。

---

## 补充：领域论文基线专项候选（2026-12-22 追加，共同寻找清单）

> **状态说明（2026-12-29 补记）**：本节及文末「建议的共同寻找顺序」为
> 2026-12-22 的历史候选讨论稿，**不是当前执行计划**。AnEn（B1）、Larson
> 2016（B2）与简化物理链（B3）均已完成统一协议适配；Zhang 2015 等全文
> 已归档；**Persson 2017 GBRT（B4）经全文核实为 1–6 h 短临任务，已正式
> 移出日前基线候选**。当前基线状态以主报告
> `projects/pv_pvod_day_ahead/report_cn.md` 第 4.1、4.2 节及 `AGENTS.md` 为准。

**为什么补这份清单**：上面 6 篇是按「引用 PVOD + 摘要提 NWP + 中科院
1/2 区」检索的**新模型候选**，偏重新模型架构；其中 3 篇可映射 PVOD 的领域
论文都没有公开代码，导致一直停留在初读阶段，领域基线复现数仍为 0。
按「科研路线优先论文支撑的方法，而不是自定义」的新原则，领域基线分成
两层寻找：**A. 已读全文、确认使用 PVOD 的领域论文方法**（全文已在本地，
复现不用重新找论文）；**B. 光伏领域经典非深度/GBRT 基线文献**（方法成熟、
CPU 可实现、能在 87 折上快速形成扎实锚点）；另附 **C. 基线定义规范文献**。

说明：B、C 组的题名、作者、年份、卷页与 DOI 已于 2026-12-22 通过
**Crossref API** 逐条核准。OpenAlex 当日匿名额度耗尽（接口提示需自带
API key），为避免混用不同数据库引用数或编造数字，以下新补文献**暂不写
引用数**，后续用同一来源（OpenAlex + API key）统一补录并注明查询日期。
除 Ouyang 2025 为开放获取外，本地已有的全文 PDF 只存本地（不入 Git）。

### A 组：已读全文、确认使用 PVOD 的领域论文候选（无官方代码）

1. **Ouyang et al. 2025 — MSTFCN（建议 A 组优先动手）**
   - 出处：*Energy Informatics* 8:68 (2025)，DOI
     `10.1186/s42162-025-00531-7`（开放获取）。
   - 数据与设置（已核对全文）：PVOD station01、station08；输入过去 24 h
     LMD + 未来 24 h NWP → 未来 24 h 功率（96 步），另有可选 FMD 数据增强。
   - 复现评估：纯时序卷积网络，复杂度中等，适合无官方代码下按全文搭
     PyTorch 模型（先做单站 1 epoch CPU smoke 测速）。
   - 风险与处理：7:1:2 切分在原文 p.4 明确写为 `chronologically divided
     into non-overlapping`（按时间顺序、互不重叠；未列具体日期截点）；
     历史 LMD 24 h 窗若紧挨 `D` 日目标起点会覆盖 `D−1` 08:00 后未观测
     时段，须显式截在 `D−1` 08:00 BJT 业务时点前；建议拆「不含 FMD
     增强」与「含 FMD」两档实现，避免一次引入多个不确定部件。另注原文
     nRMSE 分母为真值均值（表内 0.379 即均值口径 37.9%，非容量归一化），
     ACC 为逐日算后再平均。

2. **Tao et al. 2024 — PTFNet（引用最高、期刊分区最高，但实现更重）**
   - 出处：*Applied Energy* 373 (2024) 123825，DOI `10.1016/j.apenergy.2024.123825`。
   - 数据与设置（已核对全文）：PVOD station01、station08；过去 LMD +
     次日 NWP + 6 个物理模型衍生特征；输出 24/36/40 h（15 min），取
     40 h 预测中最后 24 h 提交并做后处理（后处理版在原文指标上最好）。
   - 复现评估：并行时序+特征依赖提取、物理中间变量、数据增强与后处理
     模块较多，结构复杂且超参提取量大；若选它，须先做最小核心结构 smoke
     并明确与原模型的取舍清单。其 7:1:2 切分未说明是否按时间。

3. **Liu et al. 2025 — CDG（时间切分最干净，但模型最复杂）**
   - 出处：*Energy and Buildings* 329 (2025) 115212，DOI
     `10.1016/j.enbuild.2024.115212`。
   - 数据与设置（已核对全文）：PVOD 6 站（00/01/02/04/07/08）；
     train<2019-04-01、val=2019-04、test≥2019-05-01（时间顺序明确）；
     W=14 天历史 LMD/NWP + 次日 NWP → 次日 96 步；Bi-LSTM + NWP 修正 +
     季节解耦表征 + 跨域泛化多损失，原文每结果跑 5 次（RTX 2080 Ti）。
   - 复现评估：切分无随机歧义是其最大优势，可作「原设置参考列」；但多
     损失与域构造细节多，14 天历史 LMD 窗在业务使用时点需截取合法可见段，
     测试期只覆盖 2019 年 5–6 月单季节，作为统一 87 折对照需适配说明。

（Yang 2024 STLAN 因原文称「15 个候选站、50 km 内 6 邻居站」与公开 PVOD
10 站冲突，数据映射不成立，继续 `hold_data_conflict`，不硬套。）

### B 组：非深度经典与领域 GBRT 基线文献（DOI 已经 Crossref 核准）

1. **Solar Time Analog Ensemble（AnEn，太阳时相似集合）—— 首选非深度锚点之一**
   - 题录：Zhang, X., Li, Y., Lu, S., Hamann, H. F., Hodge, B.-M., & Lehman, B.
     (2019). A Solar Time Based Analog Ensemble Method for Regional Solar
     Power Forecasting. *IEEE Transactions on Sustainable Energy*, 10(1),
     268–279. DOI：`10.1109/TSTE.2018.2832634`（在线 2018，正式卷期 2019；
     完整作者含 Hodge 与 Lehman）。
   - 开放获取线索：美国能源部 OSTI 公开记录页
     `https://www.osti.gov/pages/biblio/1439549`（OSTI ID 1439549），
     可优先尝试从 OSTI 获取公开全文核对参数。
   - 方法思想：以太阳时/季节位置与 NWP 天气向量定义相似度，在历史库中
     检索相似日/时段，用其对应时刻的实测功率形成（集合）预测。
   - 迁移到 PVOD 业务协议的合法性：历史相似候选池严格限制
     `valid_bjt < train_cut_bjt`（月首−16 h），用到的全是训练截止前已
     观测的历史功率，**彻底避开 `t−24h` 不可见陷阱**，又合法用上了历史
     功率信息；纯检索加权、无梯度训练，CPU 实现快。
   - 需读全文确认：原文相似特征（是否用功率 NWP 或仅辐照/云量等气象场）、
     时间/太阳时窗口、历史搜索窗长度、确定性点预测的集合汇总方式
     （均值/中位数）以及原区域站设置与单站 15 min 差异。

2. **NWP 最小二乘优化后处理（MOS/least-squares 映射）—— 易实现的领域回归锚点**
   - 题录：Larson, D. P., Nonnenmacher, L., & Coimbra, C. F. M. (2016).
     Day-ahead forecasting of solar power output from photovoltaic plants
     in the American Southwest. *Renewable Energy*, 91, 11–20.
     DOI：`10.1016/j.renene.2016.01.039`。
   - 方法思想（据摘要与引文记录）：基于对 NWP 的最小二乘优化做日前光伏
     出力预测，原文比较 3 种变体（2 个 1 MWp 非跟踪电站，小时平均出力）。
   - 迁移评估：纯最小二乘/回归，CPU 秒级实现；但原设置是小时平均、特定
     NWP 与电站，迁到 PVOD 15 min `business_day_ahead` 属于协议适配，需
     下载全文后按原文写明的自变量组合实现（不能只拿我们现有
     `linear_swdown` 换个名字冒充论文复现）。

3. **物理模型链 / NWP 直接驱动功率转换（PVWatts 等物理基线）**
   - 题录：Mayer, M. J., & Gróf, G. (2021). Extensive comparison of
     physical models for photovoltaic power forecasting. *Applied Energy*,
     283, 116239. DOI：`10.1016/j.apenergy.2020.116239`。
     该文亦被 PVOD 2021 原文引用；另外 Dolara, A., Leva, S., & Manzolini, G.
     (2015, *Solar Energy* 119, 83–99, *Comparison of different physical
     models for PV power output prediction*, DOI
     `10.1016/j.solener.2015.06.017`，DOI 经 Crossref 核准）也是同主题
     领域物理模型比较文。
   - 方法思想：NWP 辐照（GHI/DNI/DHI）+ 温度/风速经辐照度分解与倾斜面
     转换、组件温度与功率模型链直接得到功率，零训练标签泄漏。
   - 迁移评估：本地 `projects/pv_pvod_day_ahead/local_src/vendor/` 已有补丁版 pvlib 0.8.1（或按选定模型公式
     纯 numpy 实现）；**参数必须严格取自 `metadata.csv` 的经纬度、
     `Array_Tilt`（如 S7 为 South 31°）、`Layout`、`Panel_Number` 和
     `Capacity`**，避免重蹈作者 demo 中倾角被覆盖和 Wh/m² 单位错误的坑；
     需读全文选定具体模型组合（如 Perez 转换 + PVWatts/SAPM 等）作为明确
     文献基线。

4. **领域梯度提升回归树（GBRT）—— 把树模型升级为有领域论文依据的基线**
   - 题录：Persson, C., Bacher, P., Shiga, T., & Madsen, H. (2017).
     Multi-site solar power forecasting using gradient boosted regression
     trees. *Solar Energy*, 150, 423–436. DOI：`10.1016/j.solener.2017.04.066`。
   - 方法思想：用梯度提升回归树融合多站点 NWP/地理信息做光伏预测（发表于
     光伏领域期刊 *Solar Energy*）。可用于支撑「树模型在光伏预测中的领域
     设置基线」，与我们目前固定默认超参的 XGBoost/RF 通用方法对照区分开。
   - 获取状态：本地尚无全文；需获取全文提取其输入变量、超参和调参规则，
     且在测试集外预先固定参数后再跑 87 折（随机种子至少 3 个）。

### C 组：领域基线定义规范参考（先读它统一「什么算领域基线」）

- 题录：Zhang, J., Hodge, B.-M., Lu, S., Hamann, H. F., Lehman, B.,
  Simmons, J., Campos, E., Banunarayanan, V., Black, J., & Tedesco, J.
  (2015). Baseline and target values for regional and point PV power
  forecasts: Toward improved solar forecasting. *Solar Energy*, 122,
  804–819. DOI：`10.1016/j.solener.2015.09.047`（10 位作者与卷页均经
  Crossref 核准）。
- 价值：标题即「区域与单点光伏功率预测的基线与目标值」，是领域如何定义
  baseline（持续性、智能持续性、NWP 基线、技能分数分母）的规范文献。
  **建议下一步第一份优先获取全文阅读它**，用它校准我们的领域基线清单
  和技能分计算口径（此前已废弃的 persistence skill 不能复用，但如果用
  晴空指数或合法时点的领域基线算 skill，须按该文定义来）。

### 建议的共同寻找顺序（下一步讨论用，本次未实现任何新模型）

1. **先拿两份规范/开放全文**：优先获取 C 组（Zhang 2015 基线规范文）与
   B1（Zhang 2019 AnEn，先试 OSTI 开放页），读清领域标准 baseline 定义与
   AnEn 参数细节。
2. **快速锚点（B 组）**：建议先选 **AnEn（B1）** 或 **NWP 最小二乘/物理链
   （B2/B3）** 中的 1–2 个作为非深度领域基线——实现成本低、不依赖 GPU、
   能在 87 折上先结束「领域基线为 0」的状态。
3. **正式领域深度/树基线（A 组或 B4）**：从已读全文的 **MSTFCN**（中等复杂、
   纯 CNN，建议 A 组首选）与 **PTFNet**（高引但复杂）中选 1 篇；若希望少
   踩无代码调参坑，也可考虑 **Persson 2017 GBRT（B4）** 按原文超参设置
   复现。最终由用户与助手共同拍板后再写入 `build_register.py` 并编码。
