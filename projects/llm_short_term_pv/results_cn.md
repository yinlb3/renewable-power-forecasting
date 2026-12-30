# 基于 LLM 情景条件的短期光伏功率预测：结果、评分与结论（唯一结果文档）

> 本文件是本项目**唯一的结果文档**（2026-12-30 汇总；PC3070，seed 20261222 单 seed）。
> 实验设计与冻结配置见 [research_plan_cn.md](research_plan_cn.md)；原始数据在 `reports/` 下。
> 历史分实验/复核报告（原 `reports/reviews/*`、`reports/preflight/*`、`reports/lr_range/*`）的关键内容已合并进本文件，工作区不再另设结果/复核文档；历史版本保留在 Git 历史与本地备份中。

> 本机环境（PC3070）：NVIDIA GeForce RTX 3070 Ti Laptop GPU 8GB（驱动 621.47，CUDA UMD 13.5），12th Gen Intel Core i7-12700H（20 个逻辑处理器），15.7 GiB 内存，Windows；`ml` 环境 Python 3.13.18 / torch 2.15.0+cu134 / transformers 5.27.1 / bitsandbytes 0.51.0 / accelerate 1.16.0 / flash-linear-attention 0.6.2 / triton-windows 3.9.0.post30 / numpy 2.5.5 / pandas 3.1.2 / pyarrow 26.0.1；模型 `D:/models/Qwen3.5-0.8B` BF16。

## 1. 运行有效性与 seed 20261222 流程一致性核查

- 本轮仅完成 seed `20261222` 的 exp1–exp4；配置队列中的其余 seed（`261230`、`27`、`823`、`9102`）**未运行**，本文件所有结论均为单 seed 证据。
- 流程说明：seed 20261222 的 exp1/exp2 最初在 `seed20261222_exp124_20261230` 与 `_r2_20261230` 训练，exp3 在 `seed20261222_exp3_20261230` 训练；R1 之后仅用已保存预测在 r1b / exp3_r1 目录重算指标，最终按本机格式复制/汇总到 `reports/runs/final_s20261222_exp{1,2,3,4}/`。同一冻结配置、同一 0.8B 权重、同一路线 A 缓存、同一学习率规则、同一 seed 传参方式；未重训模型。
- 自动审计（`reports/runs/seed_consistency_audit.csv`，1 seed × 17 模型 = 17 行）：

| 检查项 | 结果 |
|---|---|
| 每模型测试预测行数 / 唯一 (station,day,slot) 键 | 全部 29090 / 29090（rows 与 unique_keys 均一致） |
| 预测值/y/cap 有限性 | 全部通过（finite=True） |
| 由 preds 独立复算 nRMSE 与 metrics_overall 差异 | 最大绝对差 0.0（全部一致） |
| 训练/测试样本数 | 全部 1,908 / 84（一致） |
| 各模型参数量 | 每个模型唯一值（与配置匹配） |
| 是否复用其他 run 预测 | 审计 reused=false（原始训练元数据）；R1 仅复用同模型/同 seed 预测重算指标，无跨模型/跨 seed 复用 |
| exp4 输出 | 有点估计 35 行 lead_day + 20 行 kt 分层；分层 CI 35/20 行、分层 contrasts 28/16 行齐全 |
| 失败/缺失 | 无（审计 17 行；exp1/2/3 全部模型齐全） |

结论：seed 20261222 产物齐全、指标可由预测独立复算、无失败模型；结果对本 seed 有效。

## 2. 评分口径与模型评分（单 seed）

评分定义（单 seed 可计算项；见 `reports/runs/single_seed_scores.csv`）：
- `accuracy_score = 100 × 实验内最小 mean_nrmse / 本模型 mean_nrmse`（实验内最优=100，越高越准）；
- `efficiency_score = 100 × 实验内最小 mean_train_seconds / 本模型 mean_train_seconds`（越高越快）；
- `mean_rank` 为 seed 内按 nRMSE 升序排名（1 为最好）；
- `std_nrmse` 与 `stability_score` 需要多个 seed 估计，单 seed 不可估计（记为 NA，不参与排名/结论）。

| 实验 | 模型 | nRMSE_cap (%) | MAE (MW) | R² | 平均排名 | 精度分 | 效率分 | 训练均值 (s) | 峰值显存 (GB) | epochs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `ours_nwp` | 13.615 | 1.731 | 0.790 | 1.0 | 100.0 | 89.9 | 88.7 | 0.044 | 12 |
| 1 | `ours_hist` | 14.021 | 1.805 | 0.778 | 2.0 | 97.1 | 100.0 | 79.7 | 0.045 | 12 |
| 1 | `patchtst` | 15.049 | 1.991 | 0.746 | 3.0 | 90.5 | 75.1 | 106.1 | 0.038 | 19 |
| 1 | `time_llm` | 15.175 | 1.970 | 0.741 | 4.0 | 89.7 | 57.6 | 138.4 | 0.037 | 30 |
| 1 | `cross_var` | 16.007 | 2.132 | 0.716 | 5.0 | 85.1 | 85.9 | 92.9 | 0.031 | 17 |
| 2 | `ablation_concat_fusion` | 12.426 | 1.566 | 0.826 | 1.0 | 100.0 | 84.5 | 94.7 | 0.055 | 14 |
| 2 | `ablation_static_prompt` | 13.627 | 1.730 | 0.789 | 2.0 | 91.2 | 88.3 | 90.5 | 0.044 | 12 |
| 2 | `ours_full` | 13.646 | 1.732 | 0.789 | 3.0 | 91.1 | 93.0 | 86.0 | 0.044 | 12 |
| 2 | `ablation_no_site` | 13.940 | 1.783 | 0.781 | 4.0 | 89.1 | 100.0 | 80.0 | 0.044 | 12 |
| 2 | `ablation_shuffled_prompt` | 14.001 | 1.795 | 0.780 | 5.0 | 88.8 | 97.4 | 82.1 | 0.044 | 12 |
| 2 | `ablation_no_llm` | 14.415 | 1.841 | 0.773 | 6.0 | 86.2 | 58.9 | 135.7 | 0.062 | 17 |
| 3 | `random_backbone_b` | 12.401 | 1.562 | 0.828 | 1.0 | 100.0 | 4.3 | 1879.3 | 5.462 | 15 |
| 3 | `route_hf_lora` | 12.566 | 1.566 | 0.823 | 2.0 | 98.7 | 5.8 | 1397.4 | 5.546 | 10 |
| 3 | `random_features_a` | 12.665 | 1.591 | 0.818 | 3.0 | 97.9 | 95.9 | 84.8 | 0.044 | 12 |
| 3 | `random_backbone_c` | 12.900 | 1.735 | 0.807 | 4.0 | 96.1 | 7.3 | 1120.1 | 5.546 | 8 |
| 3 | `route_cache` | 13.666 | 1.735 | 0.788 | 5.0 | 90.7 | 100.0 | 81.3 | 0.044 | 12 |
| 3 | `route_hf_frozen` | 14.345 | 1.825 | 0.772 | 6.0 | 86.4 | 3.7 | 2178.8 | 5.462 | 12 |

主指标逐模型见 `single_seed_metrics_overall.csv`，耗时/显存见 `single_seed_timing.csv`，配对差见 `single_seed_contrasts.csv`。

## 3. 实验结果（seed 20261222）

### 3.1 实验 1：深度基线对比

| 模型 | nRMSE_cap (%) | 相对 `ours_nwp` 配对差 (pp) | 95% CI (pp) | 显著 |
|---|---:|---:|---|---|
| `ours_nwp` | **13.615** | — | — | — |
| `ours_hist` | 14.021 | 0.403 | [0.098, 0.683] | 是 |
| `patchtst` | 15.049 | 1.434 | [1.017, 1.836] | 是 |
| `time_llm` | 15.175 | 1.556 | [1.023, 2.094] | 是 |
| `cross_var` | 16.007 | 2.394 | [1.786, 3.026] | 是 |

`ours_nwp` 以 13.615% 最低；三个深度基线相对 `ours_nwp` 的差分别为 patchtst +1.434、cross_var +2.394、time_llm +1.556 pp，95% CI 均不含 0。`ours_hist` 为不同输入设置单列：14.021%，比 `ours_nwp` 高 +0.403 pp（CI [0.098, 0.683]），本 seed 下显著劣于 NWP-only。

### 3.2 实验 2：消融与 LLM 贡献

| 变体 | nRMSE_cap (%) | 相对 `ours_full` 配对差 (pp) | 95% CI (pp) | 显著 |
|---|---:|---:|---|---|
| `ablation_concat_fusion` | 12.426 | -1.224 | [-1.606, -0.837] | 是 |
| `ablation_static_prompt` | 13.627 | -0.019 | [-0.032, -0.006] | 是 |
| `ours_full` | 13.646 | — | — | — |
| `ablation_no_site` | 13.940 | 0.295 | [0.189, 0.412] | 是 |
| `ablation_shuffled_prompt` | 14.001 | 0.356 | [0.247, 0.472] | 是 |
| `ablation_no_llm` | 14.415 | 0.766 | [0.438, 1.097] | 是 |

- `ablation_concat_fusion` 12.426% 为 exp2 最佳：相对 `ours_full`（13.646%）低 -1.224 pp（CI [-1.606, -0.837]）。FiLM 零初始化门控注入弱于直接拼接投影。
- `ablation_no_llm`（参数量匹配 Transformer，210,747 vs 210,753）为 14.415%，比 `ours_full` 高 +0.766 pp（CI [0.438, 1.097]）：LLM 条件支路本身有贡献。
- 提示与站点：`ablation_static_prompt` 相对 `ours_full` 差 -0.019 pp（CI [-0.032, -0.006]），幅度极小（动态情景提示无增益）；`ablation_no_site` +0.295 pp（[0.189, 0.412]）；`ablation_shuffled_prompt` +0.356 pp（[0.247, 0.472]）。

### 3.3 实验 3：路线 A/B/C 精度—效率权衡与随机对照

| 变体 | nRMSE_cap (%) | 相对 `route_cache` 配对差 (pp) | 95% CI (pp) | 显著 | 训练 (s) | 峰值显存 (GB) | best/ran |
|---|---:|---:|---|---|---:|---:|---|
| `random_backbone_b` | 12.401 | -1.271 | [-1.662, -0.885] | 是 | 1879.3 | 5.462 | 9/15 |
| `route_hf_lora` | 12.566 | -1.105 | [-1.518, -0.707] | 是 | 1397.4 | 5.546 | 4/10 |
| `random_features_a` | 12.665 | -1.005 | [-1.321, -0.689] | 是 | 84.8 | 0.044 | 6/12 |
| `random_backbone_c` | 12.900 | -0.767 | [-1.205, -0.357] | 是 | 1120.1 | 5.546 | 2/8 |
| `route_cache` | 13.666 | — | — | — | 81.3 | 0.044 | 6/12 |
| `route_hf_frozen` | 14.345 | 0.679 | [0.442, 0.916] | 是 | 2178.8 | 5.462 | 6/12 |

补充关键两两对比（同一配对日块 bootstrap 2,000 次协议；非预先指定主对比，post-hoc）：

| 对比 | diff_pp | 95% CI (pp) | prob_better |
|---|---:|---|---:|
| random_backbone_b minus route_hf_frozen | -1.951 | [-2.487, -1.424] | 1.000 |
| random_backbone_c minus route_hf_lora | 0.337 | [0.129, 0.549] | 0.001 |
| random_backbone_b minus route_hf_lora | -0.167 | [-0.515, 0.158] | 0.837 |
| random_features_a minus route_cache | -1.005 | [-1.321, -0.689] | 1.000 |
| route_hf_lora minus random_features_a | -0.100 | [-0.371, 0.177] | 0.762 |
| random_backbone_c minus random_features_a | 0.238 | [-0.028, 0.493] | 0.040 |

- 精度排序：`random_backbone_b` 12.401% < `route_hf_lora` 12.566% < `random_features_a` 12.665% < `random_backbone_c` 12.900% < `route_cache` 13.666% < `route_hf_frozen` 14.345%。
- **路线 A**：随机特征 `random_features_a` 比真实缓存 `route_cache` 低 −1.005 pp（CI [−1.321, −0.689]），真实 Qwen3.5-0.8B 池化嵌入未优于同维随机特征。
- **路线 B**：随机初始化主干 `random_backbone_b` 比预训练冻结 `route_hf_frozen` 低 −1.951 pp（CI [−2.487, −1.424]），冻结预训练主干不如随机主干。
- **路线 C**：预训练 LoRA `route_hf_lora` 比随机主干 C `random_backbone_c` 低 −0.337 pp（即 `random_backbone_c − route_hf_lora = +0.337 pp`，CI [+0.129, +0.549]），是唯一支持预训练有小幅显著正贡献的对照；最佳 `random_backbone_b` 相对 `route_hf_lora` 的 −0.167 pp 不显著（CI [−0.515, +0.158]）。
- **效率**：cache 路线训练约 81–85 s、峰值显存 0.044 GB；HF 路线训练 1,120–2,179 s（约 19–36 min）、峰值显存 5.46–5.55 GB。`route_hf_lora` 相对 `random_features_a` 的差仅 −0.100 pp（CI [−0.371, +0.177]，不显著），低成本路线已具竞争力。

### 3.4 实验 4：NWP 条件分层（零训练，复用 exp1 预测）

**按 lead_day（nRMSE_cap %）：**

| lead_day | n | `ours_nwp` | `patchtst` | `cross_var` | `time_llm` | `ours_hist` | pair CI（patchtst−ours_nwp） |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 4352 | 15.179 | 16.459 | 17.293 | 16.031 | 15.233 | 1.272 [0.604, 1.951] |
| 2 | 4249 | 14.543 | 16.064 | 16.569 | 16.392 | 15.099 | 1.518 [0.634, 2.389] |
| 3 | 4204 | 11.807 | 12.940 | 14.731 | 12.374 | 12.678 | 1.142 [0.231, 2.073] |
| 4 | 4156 | 13.032 | 13.774 | 16.571 | 14.284 | 13.000 | 0.746 [-0.125, 1.598] |
| 5 | 4159 | 13.362 | 14.972 | 15.719 | 15.870 | 13.841 | 1.610 [0.675, 2.555] |
| 6 | 4062 | 14.075 | 15.064 | 15.608 | 14.736 | 14.872 | 1.014 [0.048, 2.034] |
| 7 | 3908 | 12.914 | 15.721 | 15.300 | 16.136 | 13.062 | 2.816 [1.890, 3.780] |

**按 NWP 晴空指数 kt 分层（nRMSE_cap %）：**

| cs_stratum | n | `ours_nwp` | `patchtst` | `cross_var` | `time_llm` | `ours_hist` | pair CI（patchtst−ours_nwp） |
|---|---:|---:|---:|---:|---:|---:|---|
| (-0.001, 0.286] | 5795 | 14.410 | 15.970 | 16.999 | 16.935 | 14.879 | 1.562 [0.842, 2.331] |
| (0.286, 0.574] | 7500 | 13.056 | 13.777 | 14.812 | 14.139 | 13.576 | 0.734 [-0.028, 1.436] |
| (0.574, 0.686] | 9046 | 11.644 | 12.749 | 13.864 | 12.386 | 12.026 | 1.107 [0.720, 1.490] |
| (0.686, 1.5] | 6749 | 15.796 | 18.119 | 18.837 | 17.847 | 16.078 | 2.309 [1.410, 3.062] |

- `ours_nwp` 在全部 7 个 lead_day 与全部 4 个晴空指数分层的点估计均最低；分层配对 CI 在 6/7 lead_day 与 3/4 kt 层不含 0。
- 例外：lead_day=4 的 `patchtst − ours_nwp` diff 为 +0.746 pp（CI [−0.125, +1.598]），中等 kt 层 (0.286, 0.574] 为 +0.734 pp（CI [−0.028, +1.436]），均跨 0（不显著）。
- 分层样本量与加权回总核对通过；分层多重比较未做额外校正，解释保留限制。

## 4. 结论与科研创新性排序

创新性评分口径（1–5，越高越好；与 5-seed 计划相同的公式）：`综合分 = 0.4×创新性 + 0.3×证据强度 + 0.2×效应量 + 0.1×完整性`。本轮仅单 seed，证据强度按单 seed 证据上限保守打分（≤3.5），不代表多种子复现强度。

| 排序 | 结论/发现 | 创新性 | 证据强度 | 效应量 | 完整性 | 综合分 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **LLM+NWP 情景条件框架在 seed 20261222 上优于全部深度基线**：`ours_nwp` 13.615% vs patchtst 15.049%/CrossVar 16.007%/Time-LLM 15.175%，配对差 +1.434/+2.394/+1.556 pp，95% CI 均不含 0；全部 lead_day 与晴空指数层点估计领先（6/7 lead_day、3/4 kt 层 CI 不含 0） | 4.5 | 3.5 | 4.0 | 5.0 | **4.15** |
| 2 | **负向警示：预训练 LLM 权重/提示嵌入不是稳定增益主因**：路线 A `random_features_a`（12.665%）优于真实缓存 `route_cache`（13.666%，−1.005 pp，CI [−1.321,−0.689]）；路线 B `random_backbone_b`（12.401%）优于预训练 frozen（14.345%，−1.951 pp，CI [−2.487,−1.424]）；仅路线 C LoRA（12.566%）相对随机主干 C（12.900%）小幅显著优（0.337 pp，CI [0.129,0.549]）；最佳随机主干 B 与 LoRA 差 −0.167 pp（CI [−0.515,0.158]，不显著） | 4.5 | 3.5 | 3.5 | 5.0 | **4.05** |
| 3 | **设计因素：concat 融合显著优于 FiLM，LLM 条件支路/站点特征/提示匹配有贡献**：`concat_fusion − ours_full = −1.224 pp`（CI [−1.606,−0.837]）；`no_llm +0.766 pp`（[0.438,1.097]）；`shuffled_prompt +0.356 pp`（[0.247,0.472]）；`no_site +0.295 pp`（[0.189,0.412]）；`static_prompt − ours_full = −0.019 pp`（[−0.032,−0.006]，幅度可忽略，动态情景提示无增益） | 3.5 | 3.0 | 3.0 | 5.0 | **3.40** |
| 4 | **效率—精度权衡**：cache 路线约 81–85 s、0.044 GB；HF 路线约 1,120–2,179 s、5.46–5.55 GB；`route_hf_lora` 相对 `random_features_a` 仅 −0.100 pp（CI [−0.371,0.177]，不显著），低成本路线已具竞争力 | 3.0 | 3.5 | 3.0 | 5.0 | **3.35** |
| 5 | **工程/环境事实**：0.8B BF16 在 8GB Laptop GPU 可完成 A/B/C 全流程；HF 峰值显存 5.46–5.55 GB；路线 A 提特征 1,454 条约 59 s（dim=1024）；单 seed exp3 墙钟约 1 h 54 min | 2.0 | 3.5 | 3.0 | 4.0 | **2.85** |
| 6 | **分层稳健性证据**：`ours_nwp` 在 7 个 lead_day 与 4 个晴空指数层点估计均最低；lead_day=4 与中等 kt 层差异不显著 | 2.0 | 3.0 | 3.5 | 4.0 | **2.80** |

**总体结论**：
1. 在 seed 20261222 上，主模型 `ours_nwp` 相对 PatchTST、CrossVar、Time-LLM 三个深度基线有明确精度优势（配对差 1.43–2.39 pp，CI 不含 0），是本轮最可靠的正面结果；但仅单 seed，尚不能宣称跨 seed 稳定。
2. 增益来源需要审慎解释：LLM 条件支路的“存在”、站点特征、提示—目标匹配以及 concat 融合方式有显著贡献；但**预训练 LLM 权重/提示嵌入本身不是稳定增益来源**（A 随机特征优于真实缓存、B 随机主干优于预训练 frozen、C 仅小幅优于随机主干），论文表述不应把增益直接归因于预训练语言知识。
3. 路线选择：追求精度可选 `route_hf_lora`（12.566%）或 `random_backbone_b`（12.401%），但需 5.46–5.55 GB 显存与 19–36 min/变体；追求效率可选 cache 类（约 81–95 s、0.04–0.06 GB），其中 exp2 的 `concat_fusion`（12.426%）与 exp3 的 `random_features_a`（12.665%）已具竞争力；`route_hf_frozen` 精度与效率均不占优。
4. 动态情景模板相对静态提示无实际增益；FiLM 让位于 concat 融合；这些属于设计与优化发现，需要后续机制诊断与多种子验证。

## 5. 不具备科研创新性的工程/实现发现（工程技巧与工程记录）

- **0.8B BF16 在 8GB RTX 3070 Ti Laptop 上可完成 A/B/C 全流程**：模型加载总参数 752,611,969（frozen）/754,037,377（LoRA）；HF 变体实测训练峰值显存 5.46–5.55 GB；单 seed exp3 墙钟约 1 h 54 min（6 变体，早停）；路线 A 提特征 1,454 条×1024 维提取循环 59.1 s（端到端约 70 s）。属于工程可行性验证。
- **LR 定标与调度**：LR range test 得 cache 类平滑最小 lr≈1.76e-3（发散点 9.62e-3）→ 取 1e-3；frozen 类最小 lr≈3.88e-3（发散点 8.40e-3）→ 取 2e-3；LoRA 按 QLoRA 配方 2e-4 并做 1 epoch 短确认（140.1 s，val 0.02059，峰值 4.00 GB）；AdamW 常量调度 + 3% 线性 warmup、weight_decay=0。属于训练配方工程。
- **提示 token 长度**：实测提示最大 129 token，1,227/1,454 条唯一提示超过 128；已将 `prompt.max_text_tokens` 由 128 提高到 160，完整保留提示、不再截断（与另一分支保留 128 截断 1 token 的做法不同，本分支按 PC3070 预检证据处理）。
- **代码与流程修复（R1/R2）**：`estimator.py` 的 `per_arm` 未定义（应为 `per_variant`）；`metrics_eval.py` 配对 bootstrap 基址未取 primary；exp4/exp1 缺少分层配对 CI；`run_exp.py` 无 `--seeds` 导致默认遍历全部 5 个 seed；runner exp4 的 `e1_labels` 作用域错误；真实缓存存在时 demo 误用真实缓存。R1 修复并只重算指标（未重训）；R2 为无修改干净复核（2/20 轮收敛）。属于工程正确性修复。
- **执行环境说明**：本机 Python 3.13 的 `tempfile` 以 0o700 建目录在 workspace-write 沙箱下不可写，导致 Triton 首次编译缓存/临时目录失败；通过本地临时启动器 `tmp/_launch.py` 让临时目录继承父权限，并把 `TRITON_CACHE_DIR`/`TEMP`/`TMP` 指到工作区 `cache/` 下解决（不改环境/不申请提权；该启动器为本地脚本，不入 Git）。属于执行环境工程记录。
- **消融清理与参数匹配**：删除无实现的 `no_profile`；`no_site` 同时关闭数值站点特征与提示站点背景；`no_llm` 与 0.8B 缓存分支参数量匹配（210,747 vs 210,753，差 6 参数）；CrossVar 移除 0.1 隐式残差混合；`shuffled_prompt` 固定 seed 确定性置换提示。属于实验控制/工程清理。
- **统计口径**：保留按日块 bootstrap 95% CI 与配对差（2,000 次、seed 20261222）、exp4 分层配对 CI/contrasts；按决定关闭 DM（`dm_enabled=false`）；exp3 关键两两对比为 post-hoc 补充。属于协议约定与探索性分析。

## 6. 局限与未决

1. **仅 seed 20261222 单 seed**：其余 4 个 seed（261230、27、823、9102）未运行；无法计算跨 seed 均值±std 与稳定性评分，所有“显著/不显著”均为单 seed 配对 bootstrap 结论，需后续 seed 复现后才可外推。
2. **仅 PVOD v5 单数据集、单切分**（按站时间 70/10/20 + 配置 embargo 两侧各 96 步，实测最小间隔 2 天）；外部效度有限，未做跨数据集验证。
3. **仅 Qwen3.5-0.8B BF16**；2B/4B 或量化方案未在 PC3070 8GB 上验证/纳入本轮；更大显存机器结果参考另一分支。
4. **GPU 浮点非确定性**：同配置两次独立训练（exp1 `ours_nwp` 13.615% vs exp2 `ours_full` 13.646%）nRMSE 差 0.031 pp，预测最大绝对差约 0.392 MW；解读时应把 <0.05 pp 级差异视为数值噪声。未启用强制确定性算法（可能与 flash-linear-attention 不兼容）。
5. **探索性/多重比较**：exp3 补充两两对比为 post-hoc；各消融/分层的多重比较未做额外校正；跨实验比较（如 exp2 `concat_fusion` 12.426% 与 exp3 `random_backbone_b` 12.401%）未做直接配对 CI，仅作点估计/效率讨论。
6. **机制未决**：FiLM 零初始化门控为何弱于 concat（门控动力学/学习率/早停交互）；预训练贡献为何在 A/B 为负、C 略正，需要多种子与机制实验。动态情景提示无增益。
7. **测试口径**：560 站点-日、29,090 白天点；按决定未输出 DM 检验；分层 CI 较宽；embargo 实现口径已在报告中如实说明。

## 7. 产物与复算路径

- 单 seed 指标/评分/配对差/分层汇总（均在 `projects/llm_short_term_pv/reports/runs/`）：
  - `single_seed_metrics_overall.csv`（17 行：exp1 5 + exp2 6 + exp3 6；含 CI）
  - `single_seed_scores.csv`（17 行；std/stability 为 NA）
  - `single_seed_contrasts.csv`（14 行：exp1 4 + exp2 5 + exp3 5 相对 primary，含 CI）
  - `single_seed_pairwise_exp3.csv`（10 行 exp3 补充两两对比）
  - `single_seed_timing.csv`（17 行耗时/显存/训练元数据）
  - `single_seed_exp4_strata.csv`（55 行：35 lead_day + 20 cs_stratum，含 CI）
  - `single_seed_exp4_contrasts.csv`（44 行：28 + 16 分层配对对比）
  - `seed_consistency_audit.csv`（17 行一致性审计，max_abs_diff=0.0）
- 逐实验结果目录：`reports/runs/final_s20261222_exp{1,2,3,4}/`（metrics/CI/contrasts/timing/summary + 每变体 meta；preds.parquet 本地保留、Git 忽略）。
- 路线 A 缓存：`reports/cache/qwen35_0p8b_prompts_1454.npz`（1,454×1024 float32，6,329,108 字节，sha256=`f1b0b37c163aab83cfe7038d827f20b0e05b6dab8dc7b1d7e6211ab95aea6880`）。
- LR range / LoRA 确认：`reports/smoke/R1_lr_range_0p8b/`（`lr_range_cache.csv/json`、`lr_range_hf_frozen.csv/json`、`lora_confirm_2e4.json`）。
- 复算方式：读取 `final_s20261222_exp*/exp*_*_s20261222_preds.parquet`，按 `100*sqrt(mean(((y-yhat)/cap_mw)^2))` 直接计算即可与 `metrics_overall.csv` 对齐（已验证 17 模型 max_abs_diff=0.0；预测键唯一、数值全部有限）。
- 历史/旧产物（旧 run 目录、estimates、reviews、preflight、lr_range 原始目录、旧 smoke、旧计划表与审稿笔记）已移入本地 `.local_backup/llm_pc3070_consolidation_20261230/`，需要时可追溯；Git 历史保留 B 版本。
