# Williams et al. 2025（Context is Key, CiK）：文本上下文必要性与误导性上下文效应（本地全文 PDF）

- **文献**：Williams A. R., Ashok A., Marcotte É., et al. *Context is Key: A Benchmark for Forecasting with Essential Textual Information.*（arXiv `2410.18959`；本地 PDF 共 58 页，ICML 2025 相关版本）。
- **阅读层级**：本地全文 PDF（`id79_williams.pdf`）定点精读关键表与结论。
- **本地唯一资产**：
  - PDF 原地引用：`D:\Project\renewable-power-forecasting\projects\llm_short_term_pv\literature\papers\id79_williams.pdf`。
  - 全文文本单份缓存（本次首次生成）：`D:\Project\renewable-power-forecasting-main\projects\llm_short_term_pv\literature\text\id79_williams.txt`。
  - 证据切片单份缓存：`D:\Project\renewable-power-forecasting-main\cache\paper_digests\id79_williams.zh_llm.txt`。
- **官方源码**：论文 p.3 明确给出 `https://github.com/ServiceNow/context-is-key-forecasting`（官方页面 `https://servicenow.github.io/context-is-key-forecasting/v0/`，GitHub API 标注 **Apache-2.0**；检索时出现的 `hydrogeohc/...` 为镜像/fork，引用应指 ServiceNow 官方）。因后台稀疏克隆卡顿已主动停止，本次未保留半拉目录，源码仅登记官方 URL。

## 1. 基准设计与模型类别（PDF p.2–3）

- CiK 专门设计“**必须理解文本上下文才能完成预测**”的任务（95% 任务基于真实应用领域数值数据，p.3），评估四大类方法：统计模型（后续表含 **ARIMA、ETS、Exp-Smoothing**）、纯数值时序基础模型（Lag-Llama、Chronos 系列、Moirai 等）、多模态时序模型（UniTime、Time-LLM、ChatTime 等）与可直接利用文本上下文的 LLM。
- 指标：**RCRPS**（相对连续分级概率评分，越低越好；作者定义 RCRPS > 5 为一次“显著失败”，直观对应预测误差距离约为典型水平 5 倍，p.30 Sec.C.5）。

## 2. 简单提示基线与小模型“上下文反噬”（PDF p.27 Table With/Without Context）

- 作者提出的 **DIRECT PROMPT**（直接把上下文文本与数值描述放进 prompt 提问）本身是一个“surprisingly strong baseline”（p.2）。
- 在表中明确区分 **With Context** 与 **Without Context** 两行结果，能直接看出“给了文本”并不总是好事：
  - `DIRECT PROMPT` + `Qwen-2.5-0.5B-Inst`：With Context 平均 RCRPS **0.463 ± 0.012**，Without Context 反而 **0.305 ± 0.007**（无上下文更好）；
  - `LLMP` + `Qwen-2.5-0.5B-Inst`：With Context **1.937 ± 0.024**，Without Context **1.318 ± 0.037**（同样无上下文更好）；
  - 而更强指令模型能利用上下文：`Llama-3.1-405B-Inst` DIRECT PROMPT 从 Without Context 的 **0.473** 降到 With Context 的 **0.159**（提升明显）；`GPT-4o` 从 **0.441** 降到 **0.274**。
  - `Time-LLM (ETTh1)`：With Context **0.476 ± 0.001**，Without Context **0.458 ± 0.002**——在 CiK 上 Time-LLM 去上下文反而略好（点估计差 0.018）。

## 3. 文本上下文导致严重失败的计数（PDF p.31, Sec.C.5 表）

- 统计各模型 RCRPS > 5 的“显著失败”实例数（With vs Without Context）：
  - `LLMP (Qwen-2.5-7B-Inst)`：With Context **107 次**失败 vs Without Context **35 次**；
  - `DIRECT PROMPT (Qwen-2.5-7B-Inst)`：With Context **10 次** vs Without Context **3 次**；
  - `ChatTime-Base`：With **21** vs Without **21**（无变化）；`Time-LLM (ETTh1)`：With **2** vs Without **1**。
- 说明模型在不该信任文本、或被文本误导时，加入上下文会显著放大尾部失败风险。

## 4. 对“打乱提示/随机提示”消融的直接启发

- 如果把与目标无关或相互矛盾的文本塞给模型，导致性能变差，可能是 CiK 所揭示的**“模型受到误导性上下文干扰”**——尤其参数较小/适配不足的模型更容易被干扰。
- 因此 `shuffled_prompt` 性能下降**不能自动等价于“有用语义匹配起作用”**：它既可能是破坏了有益上下文，也可能只是引入了错误上下文造成干扰。要做干净的语义增益证据，应区分“去掉文本（纯数值对照）”、“同分布但不含额外信息的文本（静态模板）”、“保留站点一致、仅扰动目标变量的配对文本”。

作者：yinlb；整理日期：2026-12-30