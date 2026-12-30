# 马敏涵等 2026《中国电力》：LLM 电力预测基线组合与指标口径核查（工程评估视角）

- **文献**：马敏涵, 袁彤彤, 高洪超, 等. 基于预训练大语言模型的多源多尺度负荷预测方法[J]. *中国电力*, 2026, 59(12): 132–145. DOI `10.11930/j.issn.1004-9649.202606091`。
- **阅读层级**：本地全文 PDF（14 页）精读；本篇聚焦基线清单、实验规范与指标一致性（LLM 模板视角另见跨方向笔记）。
- **共享唯一资产（不复制）**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\id73_zh.pdf`。
  - 全文文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\id73_zh.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\id73_zh.zh_llm.txt`。

## 1. 工程任务与训练开销（PDF p.8–9）

- 两个数据集采样粒度不同，任务设定也不同：广西 **1 h 间隔**，历史 **36 h** 预测未来 **12 h**（token 含 12 点）；Ausgrid **15 min 间隔**，历史 **7 天** 预测未来 **1 天**（token 含 96 点）（p.9 Sec.3.2.1）。
- 训练超参（p.8）：batch 32、Adam 初始 lr **1e-4**、MSE 损失、最大 **3 epochs**、固定 seed **2021**；总参数约 `1.25e8`、可训练参数 `1e6` 量级，单批推理耗时报告为 **9.21 ms / 20.70 ms**、峰值显存 **516.02 MB / 960.94 MB**（p.9）。

## 2. 基线完整清单（PDF p.11 表 12、表 13）

- 相比摘要里只点名的 ARIMA、LSTM、PatchTST、AutoTimes，全文两张主对比表实际包含 **9 类对照 + 本文方法**：
  1. **ARIMA**（传统统计基线，误差显著大：广西 MSE 6.1124，Ausgrid MSE 4.2528）；
  2. **Persistence / Naive**（持续性基线）；
  3. **单层 LSTM**；
  4. **MLP**；
  5. **PatchTST**；
  6. **GRU**；
  7. **DLinear**；
  8. **NLinear**（PDF 表 12 中印为 `NLinea`）；
  9. **AutoTimes-baseline**（作者明确说明把 AutoTimes 原始方法**迁移到多站点数据集**后构造的基线）。
- 结论表述（p.11）：相对最优基线 MSE 分别降低 **4.8% 和 6.6%**；同时作者报告在部分场景（如工作日/周末/早晚高峰）做分层误差表，并给站点级四分位误差箱线图（表 11、表 9）。

## 3. 指标与表格抽取核查（重要）

- **PDF 字体映射陷阱**：表 12–13 与式(20)–(24) 中，PDF 文本层把 `MSE` 抽成了 `EMS`、把 `MAE` 抽成 `EMA`、把 `RMSE` 抽成 `ERMS`、把 `SMAPE` 抽成 `ESMAP`；按列内数值与正文可核实真实含义。
- 表内第 1、4 列满足平方根关系：例如本文广西 `0.2404` 开平方为 **0.4903**（第 4 列），本文 Ausgrid `0.3563` 开平方约 **0.5969**，确认第 1 列为 MSE、第 4 列为 RMSE。
- **R² 与 MSE 的内部不一致**：式(22)（p.9）明确给出标准公式 $R^2 = 1 - \frac{\sum (y_i-\hat y_i)^2}{\sum (y_i-\bar y)^2}$，且说明 $\bar y$ 为参与计算的测试样本真实值均值。在同一测试集和该公式下，MSE 更低者 R² 必须更高；但表中：
  - Naive 的广西 MSE `1.6723` 远大于本文 `0.2404`，表中 R² 却为 `0.8486` vs 本文 `0.8173`；
  - AutoTimes-baseline 的广西 MSE `0.2524` 高于本文 `0.2404`，R² 却为 `0.9162` vs `0.8173`（Ausgrid 表同样存在本文 MSE 低于 PatchTST `0.3563 < 0.3815` 而 R² `0.6093 < 0.7242`）。
  - 可能原因（尚未由作者说明证实）：表中 R² 是按站点分别算 R² 后取平均、或表格列数据错位/排版误植。**因此本文的基线设置与超参可放心参考，R² 列具体数字不可直接引用**，需回纸质/PDF 版面或联系作者核实。

## 4. 对国内电力工程期刊基线与写作的参考

- 国内核心期刊的 LLM 电力论文实际采用的基线谱系是：**传统统计（ARIMA）+ 经典持久性（Naive）+ 常规深度网络（LSTM/GRU/MLP）+ 现代时序骨干（PatchTST/DLinear/NLinear）+ 同类迁移 LLM（AutoTimes）**——并不局限于纯 Transformer 模型，也不要求把非深度基线接入 LLM 内部。
- 外生气象用真实值（本文用于上限实验）必须明确区分，并补充 NWP 扰动测试——这是值得学习的规范做法。

## 5. 跨方向关联

- token 级外生语义模板与参数冻结视角：[ma-2026-pllm-token-prompt.md](../../../llm_short_term_pv/literature/reading_notes/ma-2026-pllm-token-prompt.md)。

作者：yinlb；整理日期：2026-12-30