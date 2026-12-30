# Jin et al. 2024（Time-LLM）：Prompt-as-Prefix 提示结构、消融标号与官方源码核对

- **文献**：Jin M., Wang S., Ma L., et al. *Time-LLM: Time Series Forecasting by Reprogramming Large Language Models.* ICLR 2024。
- **阅读层级**：本地全文 PDF（24 页）+ 官方 GitHub 源码快照逐行核对（非仅凭论文描述）。
- **本地唯一资产**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\id76_jin.pdf`。
  - 全文文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\id76_jin.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\id76_jin.zh_llm.txt`。
  - 官方源码本地单份克隆：`D:\Project\renewable-power-forecasting-main\cache\ref_code\time_llm`（commit `b13e881f86cd0475ce1b72c17110430663334955`，**Apache-2.0**，含 `LICENSE`）。
- **上游地址**：`https://github.com/KimMeen/Time-LLM`，核心模型文件 `models/TimeLLM.py`（含 `ReprogrammingLayer`）。

## 1. PaP 真实信息流（PDF p.4–6 Fig.2–4 + 源码 `Model.forecast`）

- 论文提出两模块：**Patch Reprogramming**（数值 patch 对齐到文本原型空间）与 **Prompt-as-Prefix (PaP)**（p.4–5）。
- 提示词三部分组成（p.6 正文明确列出）：**(1) dataset context（数据集背景），(2) task instruction（任务指令），(3) input statistics（输入统计）**；代码中统计为每个变量输入序列的 `min`、`max`、`median`、`trend`（upward/downward）、`top 5 lags`（自相关 FFT 取 top_k=5），转成原始浮点字符串（源码与 p.5 Fig.4 一致）。
- **源码关键顺序（`models/TimeLLM.py` `forecast`）**：
  1. 输入 `x_enc` 先做非仿射实例归一化 `Normalize`，按通道 reshape 为 `(B*N, T, 1)`；
  2. 文本提示只经 `get_input_embeddings()(prompt_ids)` 得到**逐 token 的 `prompt_embeddings` 序列，不做 mean-pooling**；
  3. 数值序列经 `PatchEmbedding` 得 patch tokens，再用 `ReprogrammingLayer` 以数值 patch 为 query、压缩词表词嵌入 `source_embeddings = mapping_layer(word_embeddings)` 为 key/value 做多头交叉注意力；
  4. `llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)` 拼接后送入冻结 LLM（`inputs_embeds`）；
  5. 输出端取数值 patch 对应位置（`dec_out[..., -self.patch_nums:]` 经 `FlattenHead` 投影预测），而非池化提示 token 的输出。
- 因而 PaP 中**数值 patch 是随样本高维变化的主体**，文本前缀作为上下文参与自注意力；这与“把一整段中文提示池化成一个旁路条件向量”是两种不同的接入结构。

## 2. 提示消融：统计上下文有效，但原文存在编号错位（PDF p.8–9 Table 6）

- p.8 Sec.4.5 文字报告：
  - 换用更少层数/不同 LLM 性能平均退化约 **9.2%**（少样本超过 17%）；
  - 去掉 Prompt-as-Prefix（B.2）标准/少样本分别退化 **>8% / >19%**；
  - **去掉输入统计导致平均 MSE 增加 10.2%**（原文措辞为 hurt the most）。
- **原文编号不一致（复核必须记录）**：
  - p.8 正文把“去掉输入统计”标为 **C.1**；
  - p.9 与 p.22 **Table 6** 中印的却是：`C.1 w/o Dataset Context`、`C.2 w/o Task Instruction`、`C.3 w/o Statistical Context`；且 Table 6 下方正文又写 `C.2 and C.1 ... 7.7% and 9.6%`。
  - 按表内标签，`w/o Statistical Context` 应对应 **C.3**；p.8 的“C.1 = 输入统计”属正文与表格标签不一致。引用时应写“去掉统计上下文（表中 C.3，正文曾误标 C.1）平均 MSE 上升约 10.2%”，不要照抄错标号。

## 3. `w/o LLM` 的效率收益与准确率关系（PDF p.9 Table 7）

- ETTh1 不同预测长度下 `LLama (32)` 默认模型参数约 **3,404.5 M**、显存约 **32.1–39.0 GiB（表中 MiB：32,136–39,004 MiB）**、速度 **0.517–0.697 s/iter**；
- `D.3 w/o LLM` 参数量仅 **6.39–6.55 M**（约 1/530）、显存 **3,678–4,176 MiB**、速度 **0.046–0.129 s/iter**（ETTh1-96 提速约 11 倍、显存降到约 1/8.7）。
- Table 7 只列效率指标（Param./Mem./Speed），`w/o LLM` 的精度行应在消融主结果表核对，**不能把 Table 7 当作 w/o LLM 精度不掉点的证明**。

## 4. 重编程可视化与原型语义（PDF p.9 Fig.5）

- 学习后仅少数文本原型列参与 patch 重编程（稀疏激活）；高频相关词簇示例为 `{periodic, seasonal, ...}`、`{quantile, average, ...}`，说明部分原型承载的是“时序统计/周期描述词”而非具体业务语义句子。

## 5. 对提示词改造的启示与边界

- 文献里“输入统计提示有效”是在 **提示 token 前缀 + 数值 patch 重编程 + LLM 内部交互** 的结构下成立的；若改为把提示池化成单一向量做外部旁路，统计信息到预测的路径已改变，不能直接引用 10.2% 为自己的旁路提示背书。
- 若借鉴开源方案改造，最小可复用核心是：**保留前缀 token 序列（不池化）+ 词表原型重编程数值 patch + 从数值 patch 位置读出预测**；文字模板沿用三段式（背景/任务/统计）即可，不必照抄特定硬件参数。

## 6. 跨方向关联

- 光伏/工程适配视角笔记：[jin-2024-pap-pv-adaptation.md](../../../pv_pvod_day_ahead/literature/reading_notes/jin-2024-pap-pv-adaptation.md)。

作者：yinlb；整理日期：2026-12-30