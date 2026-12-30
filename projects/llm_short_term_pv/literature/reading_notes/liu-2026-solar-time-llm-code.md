# Liu et al. 2026（SolarTime-LLM）：光伏重编程 LLM 的开源代码精读（未读出版社 PDF）

- **文献**：Liu R., Huang Z., Li Y., Yuan C., Xu P., Wang Y. *Ultra-short-term photovoltaic power prediction based on reprogrammed large language models.* *International Journal of Electrical Power & Energy Systems* (IJEPES)，2026 年 2 月，DOI **`10.1016/j.ijepes.2026.111642`**（Crossref API 核准）。
- **阅读层级**：**官方开源代码全量本地快照精读 + 公开摘要/Highlights 核对；未读出版社 PDF 全文**（ScienceDirect 页面曾被反爬拦截，遵守规则未再请求其 PDF）。
- **本地唯一资产**：
  - 官方源码本地单份克隆：`D:\Project\renewable-power-forecasting-main\cache\ref_code\solar_time_llm`（commit `a07472bb02f05d89c69e4709ed319bc61464e9ce`，**Apache-2.0**，含 `LICENSE`）。
  - 本地无 PDF、无 PDF 提取文本、无 PDF 拆解切片（避免生成冒充论文全文的伪文本）。
- **官方仓库与论文页**：仓库 `https://github.com/18271631957/SolarTime-LLM`；论文落地页 `https://doi.org/10.1016/j.ijepes.2026.111642`（供用户浏览器手动下载 PDF，脚本不访问）。

## 1. 公开摘要与仓库定位（Crossref / 公开检索摘要核对）

- 任务：超短期光伏功率预测，针对复杂天气下鲁棒性不足与跨站泛化问题。
- 公开 Highlights 提及 **SolarTime-LLM**、**MFGFR**（多尺度动态捕获模块）与领域定制的 **Simplified Prompt-as-Prefix (SPaP)**。

## 2. 源码结构核对（`models/SolarTimeLLM.py`）

- **主干与冻结**：`load_llm(configs.llm_name, configs.llm_layers)` 加载 LLM，`for param in self.llm_model.parameters(): param.requires_grad = False` 冻结主干。
- **输入通道拆分（`forward`）**：实例归一化后，`x_power = x_enc[:, :, -self.n_targets:]`（`self.n_targets=1`），`x_cov` 为剩余协变量并拼入 `batch_x_mark` 时间特征；`self.n_cov = 1 + 5`（注释为 1 协变量 + 5 时间特征，具体配置由运行脚本给定）。
- **多尺度切分与门控融合**：`MultiScalePatcher` 用三组 `(patch_len, stride)` 产生短/中/长 patch（代码注释示例 47/15/7 个 patch），`MultiscaleLinearFusion` 各自 Linear 投影到 `embed_dim` 后拼接；`GatedFusion` 分别编码协变量 patch 和功率 patch，通过 sigmoid 门控加权（`gate * cov + (1-gate) * power`）再经交互线性层融合。注意：这与旁路文字 FiLM 不同，它是**数值协变量与数值功率之间的门控融合**。
- **频域辅助重编程（`ReprogrammingLayer`）**：在标准 query/key/value cross-attention 基础上，还对 `target_embedding` 做 `torch.fft.rfft` 取幅值、线性投影后拼入 query 投影，再与压缩词表词嵌入原型做注意力。
- **PaP 拼接与输出读取**：`prompt_embeddings` 取 LLM 输入嵌入层逐 token 向量，`llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)` 进冻结 LLM，最终 `output_projection` 后切 `[:, -self.pred_len:, :]` 并取 `[:, :, -1:]` 目标通道——**仍是取数值 patch 位置输出，不是池化提示向量**。

## 3. 源码中的提示模块（`layers/Prompt.py`）

- `get_simple_prompt(x_enc, pred_len)`：固定背景描述（光伏电站监测数据、辐射 W/m²、功率单位文本）+ 任务句 `forecast the next {pred_len} steps given the previous {seq_len} steps information`，模板固定，**不随样本统计变化**。
- `get_calculate_prompt(x_enc, pred_len)`：沿用 Time-LLM 风格模板，包含 min、max、median、趋势（upward/downward）和 top-5 lags；统计用 PyTorch 张量计算并直接 `str(...tolist())` 转字符串。
- **实现粗糙点（源码实证，不必照搬）**：
  1. `SolarTimeLLM.py` 调用提示函数时传的是 `x_enc[:, :, -1:]`——即**历史功率通道**，而 `Prompt.py` 的注释和描述句却写着统计辐照/包含 radiation 等文字；
  2. 描述字符串里存在单位混排（同一句同时出现 `W/m ²`、`)` 和中式括号 `）`、`kW`），起止标记写成 `<|start_prompt|>` 与 `<|<end_prompt>|>`（后一个不配对）。
  3. 这印证了前次结论：**文献开源代码值得借鉴的是整体 PaP/重编程数据流，而不是把它的字符串模板逐字当作标准答案**。

## 4. 对光伏场景改造的可用与不可用部分

- **可借鉴**：数值多尺度 patch 融合 + 词表原型重编程 + 提示前缀拼接进冻结 LLM + 取数值 patch 输出头的完整数据流（Apache-2.0 许可，可在保留版权与许可声明前提下参考结构）。
- **不可直接照搬**：它的提示统计针对历史功率（超短期历史驱动任务）；若做纯 NWP 驱动未来多日预测，统计应改为对未来 NWP 各通道（如 GHI、DNI、温度）的物理一致摘要，且去除模板字符串错误。

## 5. 待补项

- 若需引用其数据划分、对比基线、跨站测试与精度提升百分比，须用户浏览器下载出版社 PDF 后补做全文精读（下载入口见上，脚本不访问 ScienceDirect）。

作者：yinlb；整理日期：2026-12-30