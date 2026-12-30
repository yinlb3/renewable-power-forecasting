# Xue & Salim（PromptCast）：数值逐字文本化提示范式与原文局限（本地全文 PDF）

- **文献**：Xue H., Salim F. D. *PromptCast: A New Prompt-based Learning Paradigm for Time Series Forecasting.* IEEE TKDE（论文库本地 PDF 版本 18 页，期刊引用见乔骥文后 `2024, 36(11): 6851–6864`）。
- **阅读层级**：本地全文 PDF（`id77_xue.pdf`）定点精读。此前笔记仅将其列为粗读条目，本次升级为全文 PDF 笔记；**PDF 文件原地引用不复制**。
- **本地唯一资产**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\id77_xue.pdf`。
  - 全文文本单份缓存（本次首次生成）：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\id77_xue.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\id77_xue.zh_llm.txt`。
- **官方代码/数据**：`https://github.com/HaoUNSW/PISA`（PDF p.2、p.5 脚注核实；仓库含 `Prompting/` 与 `Dataset/` 等目录，GitHub 未标 LICENSE，仓库本身含数据集，故本次未整库下载）。

## 1. PromptCast 与旁路提示的本质区别（PDF p.1–3）

- 核心思想：把数值输入序列与数值输出序列**同时转成自然语言句子**，把时序预测变成 **sentence-to-sentence（句子到句子）生成任务**（p.1），用 T5、BART、Pegasus 等语言生成模型的 `ConditionalGeneration` 方式直接解码出数值文本（p.4–5）。
- 模板结构（p.3 Sec.II.B）：分为 **Context（历史信息描述）+ Question（预测目标时刻提问）** 作为 input prompt；**Answer（目标数值自然语言句）** 作为 output prompt（训练标签/评测解析对象），类似机器翻译的 source/target 对。

## 2. 提示模板原文实例（PDF p.3 Table I）

- 温度场景（CT）原文模板：
  - Context: `From {t1} to {tobs}, the average temperature of region {Um} was {xm_t1:tobs} degree on each day.`
  - Question: `What is the temperature going to be on {tobs+1}?`
  - Target/Answer: `The temperature will be {xm_tobs+1} degree.`
- **真实样例原句**：`From August 16, 2019, Friday to August 30, 2019, Friday, the average temperature of region 110 was 78, 81, 83, 84, 84, 82, 83, 78, 77, 77, 74, 77, 78, 73, 76 degree on each day.` → 问题询问 `August 31, 2019, Saturday` → 回答 `The temperature will be 78 degree.`
- 对比要点：PromptCast 把**逐个历史数值原样列进句子**，而非只写 3 个均值/波动统计量；模型要学的是从数字序列 token 直接生成目标数字 token。

## 3. 基线、设置与作者承认的局限（PDF p.4–6, p.11–12）

- 语言生成侧测试 10 个 NLG 模型（T5、BART、BlenderBot、Pegasus 等，Table VI 列出 T5-base 891.7 MB、BART-base 557.8 MB 等权重体积，p.6）；同时对比 **数值型时序基线**（含 FEDformer 等数值模型，p.4–5）。
- 评测设置覆盖 train-from-scratch、zero-shot、multi-step、multivariate，并使用自建的 PISA 数据集（311,932 个样本，3 个真实场景子集，值域覆盖负数、大数值、小/规则值，p.3 Table II）。
- **作者自陈局限（p.11）**：在多变量对比中，PromptCast 生成的描述虽然合理、缺失率低，但 **RMSE 差于 Transformer 数值基线**；作者推测原因是“当前提示（prompts）不能充分表征不同特征之间的关系”。

## 4. 对本研究的启示

- PromptCast 代表“**把数值序列逐字变成文本，让 LLM 直接读数字并生成数字**”路线；Time-LLM 代表“**数值 patch 重编程进嵌入空间，文字只做前缀**”路线；我们的旁路缓存提示代表第三种“**文本情景摘要编码成向量条件**”。三者引文和结论不可混用。
- p.11 的作者自陈（多特征关系在纯文本提示中难表达）从外部文献侧面说明：若提示只保留几个汇总统计，面对强 NWP 数值输入时信息瓶颈明显，数值支路为主是合理架构。

作者：yinlb；整理日期：2026-12-30