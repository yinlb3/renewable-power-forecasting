# Zheng et al. 2025：模态对齐与线性/随机对照、残差独立性诊断（LLM 方向）

- **文献**：Zheng L. N., et al. *Understanding Why Large Language Models Can Be Ineffective in Time Series Analysis: The Impact of Modality Alignment*（arXiv 预印本，笔记库另按 KDD 2025 相关条目索引）。
- **阅读层级**：本地全文 PDF（25 页）精读与页码定点回查。
- **本地唯一资产**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\extra02_zheng_modality_alignment_arxiv.pdf`。
  - 全文文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\extra02_zheng_modality_alignment_arxiv.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\extra02_zheng_modality_alignment_arxiv.zh_llm.txt`。
- **官方代码地址（PDF p.1 脚注核实，本次未克隆仓库）**：`https://github.com/IcurasLW/Official-Repository_Understanding_LLM_for_Time_Series_Analysis`。

## 1. 核心论断与对照对象（PDF p.1–2）

- 作者将 LLM 时序无效归因于**模态对齐（modality alignment）**不足，而不是数值序列本身不可预测。
- 重点对照对象包括单层线性模型、DLinear/FITS/OLS 等轻量线性证据，以及**随机初始化 LLM**。作者认为许多 LLM 变体带来的收益主要来自时间序列内部结构或重新设计的数值编码器，而非语言知识（p.2 贡献点 (4)）。
- 系统拆解的重编程组件包括 **LayerNorm 微调、text-time alignment（文本-时序对齐）和 LoRA 微调**（p.2），说明不能把一个集成多个改动的完整模型结果归功于预训练语言权重。

## 2. 预测残差独立性诊断（PDF p.6–7，Durbin–Watson 与 ACF）

- 理论出发点（p.6）：若预测充分捕捉了标签的时间依赖关系，则残差 `e_t` 应近似独立（白噪声）；若残差仍显著自相关，说明模型没有把时序依赖建模好。
- 工具（p.7）：**Durbin–Watson（DW）检验**（原文 Eq.2 附近）与残差自相关函数 **ACF** 图；计算残差定义为预测值与真实标签之差 `e_t`。
- 该方法对点预测工程研究的优点：不只看总 nRMSE/MSE 高低，还能检验误差结构是否保留了可利用的时序自相关。

## 3. 与 Time-LLM / OFA / CALF / S2IP 的实现层核对（PDF p.3, p.11）

- p.3 对 S2IP 的描述：把序列分解为 seasonal、trend、residual 三类分量，切 patch 后选取 top-K 语义文本原型拼到 TS embedding 前——说明重编程“原型的选择方式”是各方法差异来源之一。
- 附录 p.11：分类任务只替换输出投影头维数并对序列 patch；作者复用了原数据集论文的 Time-LLM prompt 文本，并指出原实现 S2IP/TimeLLM 在 `forward` 内生成提示统计导致单核 CPU 数据预处理瓶颈，在官方代码中对此做了加速（p.11）。这提醒我们：**提示统计若在训练 forward 里即时字符串拼接，CPU 开销可远超 GPU 前向本身**。

## 4. 对提示与随机对照设计的启示

- 单层线性（OLS/Ridge）与随机初始化 LLM 是该方向文献中最常见的两个基线锚点；OLS/DLinear 类基线可与提示分支消融并行存在。
- 对“打乱提示/随机提示”类控制：若只改变残差很小或模型根本不读该支路，掉点幅度天然有限；可辅以残差自相关或中间表示敏感性检查，区分“模型忽略支路”与“支路本身无信息”。

## 5. 待核项

- 本地 PDF 为 arXiv 25 页版本；若与正式会议版页码引用，正式投稿前需按会议版核对页码（机制与数字结论可先在本地缓存回查）。

作者：yinlb；整理日期：2026-12-30