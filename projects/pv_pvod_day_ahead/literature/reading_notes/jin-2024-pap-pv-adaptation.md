# Jin et al. 2024（Time-LLM）：领域基线清单与重编程适配规范（光伏适配视角）

- **文献**：Jin M., et al. *Time-LLM: Time Series Forecasting by Reprogramming Large Language Models.* ICLR 2024。
- **阅读层级**：本地全文 PDF + 官方源码快照核对；本篇为**光伏/工程基线适配视角**独立笔记，与 LLM 提示源码视角笔记分开记。
- **共享唯一资产（不复制）**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\id76_jin.pdf`。
  - 全文文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\id76_jin.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\id76_jin.zh_llm.txt`。
  - 官方源码本地快照：`D:\Project\renewable-power-forecasting-main\cache\ref_code\time_llm`（Apache-2.0，commit `b13e881f...`）。

## 1. 原文基线池与评测管线（PDF p.6, p.14）

- p.6 正文列出的基线分三类：
  1. **Transformer 系列**：PatchTST、ETSformer、Non-Stationary Transformer、FEDformer、Autoformer、Informer、Reformer；
  2. **近期竞争模型（含 LLM 适配）**：GPT4TS、LLMTime；
  3. **轻量/线性基线**：**DLinear**、TimesNet 等（p.8 Table 4 完整列出 `GPT4TS, DLinear, PatchTST, TimesNet, FEDformer, Autoformer, Stationary, ETSformer, LightTS, Informer, Reformer`）。
- p.14 说明基线评测在 `thuml/Time-Series-Library`（TSLib）统一管线中执行；对比指标 MSE、MAE。注意基线名称里的 `ETSformer` / `LightTS` 是 Transformer/轻量网络结构，不要误当经典指数平滑 ETS 或 LightGBM。

## 2. 少样本与跨域零样本协议（PDF p.8 Table 4–5）

- 少样本设置报告 **10% 与 5% 训练数据**（Table 4 为 5% 训练比例，预测长度跨 `{96, 192, 336, 720}` 四个 horizon 平均）；与 GPT4TS 比，10% / 5% 少样本误差降低幅度分别为 **7.7% / 8.4%**。
- 跨域零样本设置（Sec.4.4）在源域训练、目标域直接测试（如 ETTh1→ETTh2 等 8 种跨数据集方向），报告相对第二优平均 MSE 降低超 **14.2%**、比 LLMTime 提升超 **75%**（p.8）。这说明原文中“prompt + 重编程”的价值主张主要在**少样本与跨域迁移**，不只是常规全样本拟合。

## 3. 消融与效率数据在工程适配中的引用要点（PDF p.8–9 Table 6–7）

- 提示消融中 B.1 `w/o Patch Reprogramming`、B.2 `w/o Prompt-as-Prefix`、C.1 `w/o Dataset Context`、C.2 `w/o Task Instruction`、C.3 `w/o Statistical Context` 在 Table 6 有明确行名；**注意 p.8 文字把 statistical context 的编号误写成 C.1**，引用时应写名称 `w/o Statistical Context` 并标注表中 C.3（统计上下文去除平均 MSE +10.2%）。
- Table 7 报告 `w/o LLM` 参数从约 34 亿降到约 **640 万**、ETTh1-96 速度从 0.517 s/iter 提升到 0.046 s/iter，但精度需结合精度消融表一起看。

## 4. 对光伏国际前沿改造应用的写法参考

- 若将 PaP 改造到光伏 NWP→功率任务，正文宜明确列出**适配点清单**：输入通道改为哪些 NWP/气象变量、历史功率是否输入、输出头预测 horizon 与采样间隔、训练数据量与超参策略、冻结层范围。
- 本仓库既有领域适配实践（如 MATNet 纯 NWP 适配、Cross-Unet 单独列表）与这一规范一致：说明“改编自哪篇工作 + 改了哪些输入/输出假设”，比直接以原论文名报出改造结果更准确。

## 5. 跨方向关联

- PaP 提示源码与公式核对视角：[jin-2024-time-llm-pap.md](../../../llm_short_term_pv/literature/reading_notes/jin-2024-time-llm-pap.md)。

作者：yinlb；整理日期：2026-12-30