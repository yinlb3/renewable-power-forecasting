# Tan et al. 2024：LLM 时序预测的预训练贡献与 LLM-free 消融（机制归因视角）

- **文献**：Tan M., Merrill M. A., Gupta V., et al. *Are Language Models Actually Useful for Time Series Forecasting?* NeurIPS 2024（38th Conference on Neural Information Processing Systems）。
- **阅读层级**：本地全文 PDF 精读与定点回查（正文 + 附录关键页，已核实页码）。
- **本地唯一资产（不复制、不重复下载）**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\id78_tan.pdf`（sha256 见资产登记表）。
  - 全文文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\id78_tan.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\id78_tan.zh_llm.txt`。
- **官方复现代码**：`https://github.com/BennyTMT/LLMsForTimeSeries`（原文 PDF p.1 脚注 1 与 p.14 核实；本次未落盘该仓库源码，仅记录官方地址）。

## 1. 研究对象与核心问题（PDF p.1、p.3 Table 2）

- 针对 2023-12 至 2024-05 间三类高关注方法（GitHub 星标合计约 1,245）：
  - **OneFitsAll / GPT4TS**：GPT-2，Add&Norm 参数微调；
  - **Time-LLM**：LLaMA，冻结主干（None/Freeze）；
  - **CALF**：GPT-2，LoRA 微调。
- 核心论断（p.1 摘要）：去掉 LLM、换成基础注意力层或基础 Transformer 块，多数情况下性能不降反升，而计算成本低若干数量级。作者明确限定结论射程（p.1–2）：并非宣称语言模型未来永远无用，而是指出当前这三类流行适配方法中语言模型未表现出必要贡献。

## 2. 三组核心消融与预训练/微调四组合（PDF p.4、p.7–8）

- **LLM 结构消融（Sec.3.2, p.4，图 1）**：其余部分保持可训练不变：
  1. `w/o LLM`：完全移除语言模型，输入编码直接进原方法的输出投影层；
  2. `LLM2Attn`：换成一个随机初始化单层多头自注意力；
  3. `LLM2Trsf`：换成一个随机初始化单层 Transformer block。
- **预训练 × 微调 2×2 对照（p.7–8, Table 5）**：比较 `Pre+FT`、`Pre+woFT`、`woPre+FT`（随机初始化+微调）、`woPre+woFT`（随机初始化+冻结，作者称等效随机投影基线）。
  - **微调条件下**：8 个数据集上按 MAE/MSE 统计最优次数，`Random Initialization + Finetune` 获 **8 次**最优，`Pretraining + Finetune` 仅 **3 次**（p.8）。
  - **冻结不微调条件下**：结果方向相反——`Pretrain + No Finetuning` 获 **5 次**最优，而 `Random Initialization + No Finetuning` 为 **0 次**（p.8）。
  - **精读要点**：不能笼统概括为“随机权重总胜过预训练”。原文证据是：**参与下游训练时，随机初始化主干有很强竞争力；完全冻结主干时，预训练结构先验明显优于无结构随机网络**。

## 3. 序列依赖检验：输入打乱/掩码（RQ4，PDF p.8 Table 6）

- 若模型真正利用了 LLM 的序列/位置建模能力，打乱输入顺序应显著降低表现。作者做三类 shuffle 与 masking 检验。
- ETTh1 与 Illness 上，原版与 `w/o LLM`、`LLM2Attn`、`LLM2Trsf` 受输入打乱的性能退化比例接近（Table 6 示例：某些设定原方法退化约 50%–56%，去 LLM/换注意力后退化幅度同量级）。作者据此判断：去 LLM 前后模型对顺序扰动的敏感性没有本质变化。

## 4. 更简单的编码基线：PAttn、LTrsf 与分解变体（PDF p.9–10, p.15 App. D/E）

- **PAttn**：由 patch 投影加单层注意力组成，相比 PatchTST 去掉位置嵌入和 FFN（p.15）。在作者汇总中，`PAttn` 进入前二名的次数为 **34 次**，而全部 LLM 方法合计进入前二名 **33 次**（p.15）。
- 另三种纯数值编码器（p.15）：`LTrsf`（CALF 编码器去跨模态注意力）、`D-LTrsf` 与 `D-PAttn`（将序列分为 3 个子序列分别预测后线性组合）。
- **随机运行置信区间（p.15 Sec.E.1）**：作者强调深度/LLM 模型跨随机初始化波动，故报告多次运行 MAE/MSE 的 CI（附录 Table 9–14），并额外在 5 个原论文未评测的数据集上复核（p.15），结论不变。

## 5. 对本研究的启示（LLM 提示/机制方向）

- 提示/条件支路是否有贡献，不能只靠“完整模型 > 基线模型”判断；应区分：**模块容量存在**（去模块变差）、**预训练初始化优势**（随机初始化同构对照）、**模态/顺序敏感性**（受控扰动）三个不同命题。
- 对比随机初始化对照时必须写清**冻结还是参与训练**：Tan 的 2×2 表证明冻结与微调下结论方向可以相反。
- 若把语言模型换成轻量注意力/patch 编码器仍有效，最稳妥的工程解释是“数值编码结构与短程条件变换起主要作用”，而不是语言知识迁移。

## 6. 跨方向关联与待核项

- 光伏/工程评估视角笔记（同篇分开记、共用同一 PDF/文本/切片）：[tan-2024-llm-eval-controls.md](../../../pv_pvod_day_ahead/literature/reading_notes/tan-2024-llm-eval-controls.md)。
- 待核：本次已读本地完整 PDF（30 页）；后续复用特定表格附录（Table 9–24）时可按页码在本地 `.txt` 用 `paper_reader.py find` 精确回查，不另存切片副本。

作者：yinlb；整理日期：2026-12-30