# Tan et al. 2024：LLM-free 评估控制与多次运行置信区间（光伏工程评估视角）

- **文献**：Tan M., et al. *Are Language Models Actually Useful for Time Series Forecasting?* NeurIPS 2024。
- **阅读层级**：本地全文 PDF（30 页）精读与页码回查；本篇为**光伏/电力工程评估设计视角**独立笔记，与 LLM 机制视角笔记分开记录、共用同一套本地原稿与缓存。
- **共享唯一资产（不复制）**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\id78_tan.pdf`。
  - 全文文本单份缓存：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\id78_tan.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\id78_tan.zh_llm.txt`。
- **官方复现代码**：`https://github.com/BennyTMT/LLMsForTimeSeries`（PDF p.1 脚注核实）。

## 1. 原文复现与超参来源（PDF p.14 App.D.2）

- p.14 明确说明：复现三个参考方法时，**使用原作者仓库的超参和模型配置**；作者在消融中保持其余部分可训练并做替换对比。
- 工程期刊写评估时可将“复现协议来源”写入实验设置表（如超参继承自原实现/统一配置），无需展开评价性措辞。

## 2. 三类 LLM-free 结构消融规范（PDF p.4 图 1）

- 三个替换方案名称与含义（原文标准标签可直接借用）：
  - **`w/o LLM`**：完全移除 LLM，只保留方法原有其余结构；
  - **`LLM2Attn`**：用随机初始化的单层多头注意力替换 LLM；
  - **`LLM2Trsf`**：用随机初始化的单层 Transformer block 替换 LLM。
- 同时作者保持输入编码与最终输出层不变（或除指定替换模块外其余结构可训练），这比直接拿另一个完全不同的模型来对比更能隔离模块作用。

## 3. 随机初始化与输入打乱的控制设计（PDF p.7–8）

- **初始化控制**：按“预训练 vs 随机初始化 × 微调 vs 冻结”做 2×2 表（p.7–8）。核心数字事实：微调时随机初始化+微调 8 次最优 vs 预训练+微调 3 次；冻结不微调时预训练 5 次 vs 随机 0 次。
- **输入扰动控制（RQ4, Table 6）**：作者不只用“把提示换错”来测试模型，还对**时序输入本身**做三类 shuffle 与 masking，检验模型对时序顺序的依赖程度。原方法去 LLM 前后受打乱影响的性能退化比例接近（Table 6 中多组退化比例在约 50%–60% 区间接近）。

## 4. 工程友好基线：PAttn 与多次运行 CI（PDF p.15）

- 作者提出的 **PAttn**（patch + 单层注意力，去位置嵌入与 FFN）计算轻量，在汇总中出现前二名 34 次（超过全部 LLM 方法合计 33 次，p.15）。这为“新型复杂模块应与一个极简 patch+attention 编码器对比”提供了文献依据。
- **统计报告（Sec.E.1, p.15）**：作者明确考虑不同随机初始化导致预测波动，报告了跨运行 MAE/MSE 的置信区间，并指出文中区间幅度未改变主要结论。这提示评估新型模块时，单次 seed 的日间 bootstrap CI 与跨随机初始化 CI 回答的是不同问题，二者不要混称。

## 5. 对电力工程实验表格组织的参考

- 主对比表（领域/通用预测方法）与机制消融表（`w/o LLM` / `LLM2Attn` / `LLM2Trsf` / 随机初始化）分开呈现，层次比把所有变体混排一张表更清晰。
- 每个模型同时报告误差指标与计算开销（参数/训练时长）有助于工程选型；单纯按自定义权重计算“创新综合分”不属于文献通行做法。

## 6. 跨方向关联

- LLM 机制归因视角笔记：[tan-2024-llm-ablation.md](../../../llm_short_term_pv/literature/reading_notes/tan-2024-llm-ablation.md)。

作者：yinlb；整理日期：2026-12-30