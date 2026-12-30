# 马敏涵等 2026：PLLM 负荷预测的 token 级外生语义模板与参数冻结（LLM 提示视角）

- **文献**：马敏涵, 袁彤彤, 高洪超, 等. 基于预训练大语言模型的多源多尺度负荷预测方法[J]. *中国电力*, 2026, 59(12): 132–145. DOI `10.11930/j.issn.1004-9649.202606091`。
- **阅读层级**：本地全文 PDF（14 页，`id73_zh.pdf`）精读。
- **本地唯一资产**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\id73_zh.pdf`。
  - 全文文本单份缓存（本次首次生成）：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\id73_zh.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\id73_zh.zh_llm.txt`。

## 1. 模型与冻结策略（PDF p.8）

- 主干：**GPT-2 small**（约 1.24 亿参数、12 层解码器、隐藏维 768，加载 HuggingFace 预训练权重）。
- 可训练部分：`输入映射层、输出反映射层以及多尺度 token 映射层`；其中输入映射与输出反映射为 2 层 MLP（隐藏维 256、激活 `tanh`、`dropout=0.1`）。总参数约 `1.25×10^8`，可训练参数仅 `10^6` 量级（p.9）。
- 训练设置：PyTorch，固定随机种子 **2021**（同时固定 Python/NumPy/PyTorch 随机源），batch size **32**，优化器 **Adam**，初始学习率 **1e-4**，MSE 损失，**最大训练轮数仅 3 epochs**（p.8）。

## 2. token 级自然语言语义模板（PDF p.9–10, 表 3、表 4）

- 作者不是把功率数值逐字写进文本，而是给每个负荷 token **生成一段外生变量自然语言描述并编码成语义向量**（token 级外生变量语义描述，p.9 Sec.3.3.1）。
- 表 4 的英文生成模板原文：
  - 仅时间戳：`This is the series from {start_time} to {end_time}.`
  - 时间戳 + 温度：`This is the series from {start_time} to {end_time}. The temperature has an average of {mean value}.`
- 输入方案消融（表 3，列数值对应正文 MSE/MAE，注意 PDF 表头字体把 MSE 抽成了 `EMS`）：
  - 广西数据集：时间戳 `0.2524 / 0.3502` → 时间戳+温度 `0.2486 / 0.3459`（MSE 绝对下降仅 **0.0038**）；
  - Ausgrid：时间戳 `0.3914 / 0.4097` → 时间戳+温度 `0.3659 / 0.3874`（改善更明显）。

## 3. 关键诚实披露：外生温度用了“真实未来温度”（PDF p.10 Sec.3.3.5）

- 原文明确写明：预测阶段使用的温度数据**“基于公开历史真实气象，属于真实未来温度设定”**，相关结果只用于评估外生温度的**上限增益**；随后补充高斯噪声、随机失活、时间错位、整体偏移 4 种温度扰动来模拟预报误差、缺测与时序偏差。
- 表 10 温度扰动结果（作者采用细粒度负荷 token 基础配置）：4 类扰动下广西 MSE/MAE 几乎停在约 `0.2493 / 0.3465`（整体偏移 0.2492），Ausgrid 约 `0.3609 / 0.3857`，相对无扰动变化极小。作者据此称“对温度输入误差具有一定鲁棒性”；更审慎的解读是**在该基础配置下模型对这些小幅温度扰动本身也不敏感**。

## 4. 对提示支路设计的启示

- 这类中文核心工程文献中的“提示”其实很简短（一两句英文时间范围 + 平均外生量），大模型端以 GPT-2 特征编码 + MLP 映射为主，并未依赖复杂长篇中文天气指令；说明**简洁、信息明确的短模板在工程文献中是可接受的**。
- 工程期刊论文若使用未来外生变量，最理想是直接使用 NWP 预报；若用真实气象做上限实验，本文提供了“明确声明为上限 + 追加扰动实验”的正面写法参考（同时也提示我们报告扰动实验时要展示足够扰动强度下的敏感性曲线，而不只报单一轻扰动点）。

## 5. 跨方向关联

- 基线清单与指标一致性核查视角（同篇分开记、共用同一 PDF/txt/切片）：[ma-2026-pllm-load-baselines.md](../../../pv_pvod_day_ahead/literature/reading_notes/ma-2026-pllm-load-baselines.md)。

作者：yinlb；整理日期：2026-12-30