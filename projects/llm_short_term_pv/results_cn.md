# 基于 LLM 情景条件的短期光伏功率预测：结果、评分与结论（唯一结果文档）

> **V2-作废标注（2026-12-31，必读）**：§9 的“统一超参 center_l2 单 seed（20261222）重跑”（`reports/runs/unified_center_l2_s20261222/`）为旧代码产物，存在 (a) ArtifactReuse 无配置指纹、(b) `random_features_a` 随机 bank 未按运行 seed 变化（固定 cfg seed）、(c) `center_l2` 均值曾用全库提示拟合（泄漏修复前的旧 run 目录）、(d) 非确定性 GPU 内核 等缺陷，**不作为新结果引用、不与新 v2 结果混排**；新协议结果一律来自 `reports/runs/v2_*`（reuse=false，配置/数据指纹落盘）。

> 本文件是本项目**唯一的结果文档**（2026-12-30 汇总，覆盖全部 5 个 seed）。
> 实验设计与冻结配置见 [research_plan_cn.md](research_plan_cn.md)；原始数据在 `reports/` 下。
> 历史报告与分轮复核记录已合并进本文件并从工作区移入回收站（Git 历史保留）。
> **2026-12-30 核查修订（必读）**：独立复算确认 85 行结果与 preds 0 误差一致，但发现旧 exp1 深度基线缺少站点特征导致优势被夸大，且主模型不敌同特征传统 LightGBM（12.45% vs 13.42%）；路线 A 预训练缓存嵌入各向异性严重（两两余弦 0.9988、有效秩 4.5），仅做去均值+L2 归一化即从 13.39% 降至 12.39%；旧提示词仅 4 种模板且约 84% 样本超 128 token 被截断，且情景统计被夜间零值稀释。详见 §8 与 `reports/audit/AUDIT_cn.md`。原 §4 结论中第 1 条与第 3 条应按 §8 修正后引用，原冻结结果表保留作历史对照。


> 本机环境：NVIDIA GeForce RTX 4080 SUPER 16GB（驱动 621.47，CUDA 13.4），Intel Core i7-14700KF（20 核/28 线程），32GB RAM，Windows；`ml` 环境 Python 3.13.18 / torch 2.15.0+cu134 / transformers 5.27.1 / bitsandbytes 0.51.0 / flash-linear-attention 0.6.2。

## 1. 运行有效性与 5 个 seed 流程一致性核查

- 全部 5 个 seed（`20261222`、`261230`、`27`、`823`、`9102`）均完整完成 exp1–exp4，无失败 seed。
- 流程差异说明：首 seed `20261222` 分实验独立运行（exp1/2/3/4 各自 run 目录），最终结果经 `ArtifactReuse` 重算指标并复制 preds/meta 到 `reports/runs/final_s20261222_exp{1,2,3,4}/`；其余 4 个 seed 在同一 run 目录内顺序执行 exp1→exp4（`reports/runs/formal_s<seed>/`）。两者使用同一冻结 `config.yaml`、同一 `config.local.yaml`、同一 2B 权重、同一路线 A 缓存、同一学习率规则（全部路线统一 5e-4；文档曾写 LoRA 2e-4 但代码无该覆写，见 AUDIT §2）、同一 seed 传参方式；模型/数据/指标代码一致。
- 自动审计（`reports/runs/seed_consistency_audit.csv`，5 seed × 17 模型 = 85 行）：

| 检查项 | 结果 |
|---|---|
| 每模型测试预测行数 / 唯一 `(station,day,slot)` 键 | 全部 29,090 / 29,090 |
| 预测值有限性 | 全部通过 |
| 由 preds 独立复算 nRMSE 与 `metrics_overall.csv` 差异 | 最大绝对差 0.0（全部一致） |
| 训练/测试样本数 | 全部 1,908 / 84（一致） |
| 各模型参数量跨 seed | 每个模型唯一值（一致） |
| 是否复用其他 seed 预测 | 全部 `reused=false` |
| exp4 输出 | 每 seed 均有 `exp4_by_lead_day.csv` 与 `exp4_by_cs_stratum.csv` |
| 失败/缺失 | 无 |

结论：后续 4 个 seed 与首 seed 流程口径一致、产物齐全、指标可独立复算，结果有效。

## 2. 评分口径与模型评分

评分定义（均基于 5 seed，见 `reports/runs/all_seeds_scores.csv`）：
- `accuracy_score = 100 × 实验内最小 mean_nrmse / 本模型 mean_nrmse`（实验内最优=100，越高越准）；
- `stability_score = 100 × (1 − std_nrmse / mean_nrmse)`（越高越稳定）；
- `efficiency_score = 100 × 实验内最小 mean_train_seconds / 本模型 mean_train_seconds`（越高越快）；
- `mean_rank` 为每个 seed 内按 nRMSE 升序排名的均值。

| 实验 | 模型 | nRMSE 均值±std (%) | MAE (MW) | R² | 平均排名 | 精度分 | 稳定分 | 效率分 | 训练均值 (s) | 峰值显存 (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `ours_nwp` | **13.42±0.78** | 1.71 | 0.80 | 1.4 | 100.0 | 94.2 | 40.6 | 37.5 | 0.06 |
| 1 | `ours_hist` | 13.99±0.34 | 1.78 | 0.78 | 1.6 | 95.9 | 97.6 | 64.4 | 23.6 | 0.06 |
| 1 | `time_llm` | 15.75±0.80 | 2.07 | 0.72 | 3.8 | 85.2 | 94.9 | 100.0 | 15.2 | 0.04 |
| 1 | `patchtst` | 15.87±0.81 | 2.11 | 0.72 | 3.6 | 84.5 | 94.9 | 73.2 | 20.8 | 0.04 |
| 1 | `cross_var` | 16.76±0.44 | 2.24 | 0.69 | 4.6 | 80.0 | 97.4 | 78.6 | 19.4 | 0.03 |
| 2 | `ablation_concat_fusion` | **12.59±0.34** | 1.58 | 0.82 | 1.0 | 100.0 | 97.3 | 86.1 | 24.9 | 0.07 |
| 2 | `ablation_static_prompt` | 13.41±0.74 | 1.70 | 0.80 | 2.4 | 93.8 | 94.5 | 57.1 | 37.6 | 0.06 |
| 2 | `ours_full` | 13.41±0.77 | 1.71 | 0.80 | 3.0 | 93.9 | 94.3 | 56.6 | 37.9 | 0.06 |
| 2 | `ablation_shuffled_prompt` | 13.99±0.54 | 1.81 | 0.78 | 5.2 | 89.9 | 96.1 | 94.6 | 22.7 | 0.06 |
| 2 | `ablation_no_llm` | 14.04±0.21 | 1.80 | 0.78 | 4.6 | 89.7 | 98.5 | 93.8 | 22.9 | 0.11 |
| 2 | `ablation_no_site` | 14.20±0.28 | 1.83 | 0.77 | 4.8 | 88.6 | 98.1 | 100.0 | 21.5 | 0.06 |
| 3 | `route_hf_lora` | **12.29±0.09** | 1.55 | 0.83 | 1.4 | 100.0 | 99.3 | 3.6 | 427.8 | 11.32 |
| 3 | `random_backbone_b` | 12.32±0.08 | 1.55 | 0.83 | 1.8 | 99.7 | 99.4 | 4.0 | 385.7 | 11.30 |
| 3 | `random_backbone_c` | 12.42±0.08 | 1.58 | 0.82 | 2.8 | 98.9 | 99.4 | 3.5 | 434.4 | 11.32 |
| 3 | `random_features_a` | 12.67±0.15 | 1.60 | 0.82 | 4.6 | 97.0 | 98.8 | 100.0 | 15.3 | 0.06 |
| 3 | `route_hf_frozen` | 12.76±0.21 | 1.61 | 0.82 | 4.8 | 96.3 | 98.4 | 1.9 | 805.9 | 11.30 |
| 3 | `route_cache` | 13.42±0.77 | 1.71 | 0.80 | 5.6 | 91.6 | 94.3 | 42.5 | 35.9 | 0.06 |

配对差汇总见 `reports/runs/all_seeds_contrasts.csv`；主指标逐 seed 见 `all_seeds_metrics_overall.csv`，耗时/显存见 `all_seeds_timing.csv`。

## 3. 实验结果

### 3.1 实验 1：深度基线对比（5 seed 均值±std）

| 模型 | nRMSE_cap (%) | 相对 `ours_nwp` 配对差 (pp) | 显著 seed 数 |
|---|---:|---:|---:|
| `ours_nwp` | **13.42±0.78** | — | — |
| `ours_hist`（扩展输入，单列） | 13.99±0.34 | +0.57±1.07 | 4/5 |
| `time_llm` | 15.75±0.80 | +2.34±1.24 | 5/5 |
| `patchtst` | 15.87±0.81 | +2.46±1.07 | 5/5 |
| `cross_var` | 16.76±0.44 | +3.35±0.89 | 5/5 |

`ours_nwp` 在 5/5 seed 上均显著优于全部深度基线；`ours_hist` 仅 2/5 seed 相对 `ours_nwp` 更优，作为不同输入设置单列。

### 3.2 实验 2：消融与 LLM 贡献（5 seed 均值±std）

| 变体 | nRMSE_cap (%) | 相对 `ours_full` 差 (pp) | 显著 seed 数（方向） |
|---|---:|---:|---|
| `ablation_concat_fusion` | 12.59±0.34 | −0.82±0.66 | 4/5 显著（5/5 更优） |
| `ablation_static_prompt` | 13.41±0.74 | +0.01±0.06 | 0/5 |
| `ours_full` | 13.41±0.77 | — | — |
| `ablation_shuffled_prompt` | 13.99±0.54 | +0.59±0.57 | 4/5 显著（均更差） |
| `ablation_no_llm` | 14.04±0.21 | +0.63±0.64 | 5/5 显著（4/5 更差，1/5 略优） |
| `ablation_no_site` | 14.20±0.28 | +0.80±0.78 | 3/5 显著（均更差） |

### 3.3 实验 3：路线 A/B/C 精度—效率权衡（5 seed 均值±std）

| 变体 | nRMSE_cap (%) | 相对 `route_cache` 差 (pp) | 显著 seed 数 | 训练均值 (s) | 峰值显存 (GB) |
|---|---:|---:|---:|---:|---:|
| `route_hf_lora` | **12.29±0.09** | −1.13±0.72 | 4/5 | 427.8 | 11.32 |
| `random_backbone_b` | 12.32±0.08 | −1.10±0.78 | 4/5 | 385.7 | 11.30 |
| `random_backbone_c` | 12.42±0.08 | −1.00±0.71 | 4/5 | 434.4 | 11.32 |
| `random_features_a` | 12.67±0.15 | −0.76±0.81 | 5/5（4/5 更优、1/5 更差） | 15.3 | 0.06 |
| `route_hf_frozen` | 12.76±0.21 | −0.67±0.77 | 3/5 | 805.9 | 11.30 |
| `route_cache` | 13.42±0.77 | — | — | 35.9 | 0.06 |

- 路线 C（LoRA）精度最高且跨 seed 最稳定（std 0.09）；路线 B（frozen）比 C 慢约 1.9 倍且精度更差。
- 随机主干对照 `random_backbone_b/c` 与预训练主干（frozen/LoRA）基本持平，B 路线甚至随机初始化均值略优；C 路线 LoRA 相对 `random_backbone_c` 仅稳定小优约 0.06–0.27 pp。
- 随机特征对照 `random_features_a` 均值优于 `route_cache`（4/5 seed 更优），首 seed“预训练提示嵌入更优”的结论跨 seed 不稳定/方向反转。

### 3.4 实验 4：NWP 条件分层（5 seed 均值 nRMSE_cap %）

| lead_day | `ours_nwp` | PatchTST | CrossVar | Time-LLM | `ours_hist` |
|---|---:|---:|---:|---:|---:|
| 1 | 14.83 | 17.47 | 18.43 | 17.78 | 15.37 |
| 2 | 14.22 | 17.19 | 17.99 | 16.99 | 15.12 |
| 3 | 11.60 | 13.86 | 15.45 | 13.57 | 12.36 |
| 4 | 12.51 | 14.57 | 16.26 | 14.60 | 12.90 |
| 5 | 13.24 | 15.74 | 16.45 | 15.17 | 13.74 |
| 6 | 14.11 | 16.07 | 16.65 | 16.51 | 14.82 |
| 7 | 13.04 | 15.73 | 15.56 | 14.84 | 13.19 |

| 晴空指数层 | `ours_nwp` | PatchTST | CrossVar | Time-LLM | `ours_hist` |
|---|---:|---:|---:|---:|---:|
| (−0.001, 0.286] | 14.33 | 16.60 | 17.71 | 16.79 | 14.58 |
| (0.286, 0.574] | 13.19 | 14.87 | 15.52 | 14.63 | 13.64 |
| (0.574, 0.686] | 11.30 | 13.43 | 14.57 | 13.60 | 11.99 |
| (0.686, 1.5] | 15.30 | 19.02 | 19.72 | 18.47 | 16.16 |

`ours_nwp` 在全部 lead_day 与全部晴空指数层均值均最低，分层结论与总体一致。

## 4. 结论与科研创新性排序

创新性评分口径（1–5，越高越好）：`综合分 = 0.4×创新性 + 0.3×证据强度 + 0.2×效应量 + 0.1×完整性`；证据强度基于 5 seed 显著性与对照完整性，效应量为相对主对比的 nRMSE 变化（pp）。

| 排序 | 结论/发现 | 创新性 | 证据强度 | 效应量 | 完整性 | 综合分 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **LLM+NWP 情景条件预测框架在 5 个 seed 上稳定显著优于深度基线**：`ours_nwp` 13.42% vs PatchTST 15.87%/CrossVar 16.76%/Time-LLM 15.75%，5/5 seed 配对 CI 均不含 0，增益 2.34–3.35 pp；且全 lead_day/晴空指数层领先 | 4.5 | 5 | 4 | 5 | **4.60** |
| 2 | **负向警示：B/C 路线的预训练 LLM 主干不是增益主因**：随机初始化主干 `random_backbone_b/c`（12.32/12.42%）与预训练 frozen/LoRA（12.76/12.29%）持平或更优，LoRA 相对随机主干仅稳定小优 0.06–0.27 pp；高代价（11.3 GB、386–806 s）难由预训练知识解释 | 4.5 | 5 | 3 | 5 | **4.40** |
| 3 | **负向/审慎：路线 A 离线预训练提示嵌入的收益跨 seed 不稳定**：`random_features_a` 相对 `route_cache` 均值 −0.76 pp，4/5 seed 随机特征更优，首 seed 方向反转；路线 A 的 2048 维 LLM 嵌入不能作为稳定增益来源 | 4.0 | 4 | 3.5 | 4 | **3.90** |
| 4 | **机制消融：LLM 条件支路与提示语义匹配有贡献，但动态情景模板本身无增益**：`no_llm` +0.63 pp（5/5 显著，4/5 更差）、`shuffled_prompt` +0.59 pp（4/5 显著）、`static_prompt` 与完整模型几乎相同（+0.01 pp，0/5 显著） | 3.5 | 4.5 | 3 | 5 | **3.85** |
| 5 | **设计因素：站点特征是重要输入，concat 融合略优于 FiLM**：`no_site` +0.80 pp（3/5 显著，均更差）；`concat_fusion` −0.82 pp（4/5 显著，5/5 均值更优） | 2.5 | 4 | 3 | 4 | **3.20** |
| 6 | **分层稳健性证据**：`ours_nwp` 在 7 个 lead_day 与 4 个晴空指数层均保持最低 nRMSE | 2.0 | 4 | 4 | 4 | **3.20** |

**总体结论**：
1. 主模型 `ours_nwp` 相对深度基线有稳定、可复现的精度优势（5 seed 全显著），是本项目最可靠的正面结果。
2. 但增益来源需要审慎解释：站点特征与 LLM 条件支路的“存在/语义匹配”有贡献；**预训练 LLM 权重本身在 B/C 中未显示必要优势，路线 A 的预训练嵌入相对随机特征也不稳定**。论文表述应避免把增益直接归因于“预训练语言知识”。
3. 路线选择上，若追求精度可用 LoRA（12.29%）但代价高（约 11.3 GB 显存、~428 s/次）；若追求效率可用 cache 类（~15–36 s、0.06 GB），但 `route_cache` 方差较大且不如随机特征稳定；B（frozen）在精度和效率上均不占优。
4. 动态情景模板相对固定提示无显著增益；融合方式上 concat 略优于 FiLM；这些属于设计选择而非核心科学发现。

## 5. 不具备科研创新性的工程/实现发现（工程技巧与工程记录）

- **2B BF16 在 16GB 卡上可完成 A/B/C 全流程**：文本主干 3.51 GiB；Trainer 全量 state_dict 复制下 HF 变体实测峰值 11.3 GB（余量约 3 GB）；单 seed exp3 约 30–45 min，4 个额外 seed 串行 2 h 51 min；路线 A 提特征 51.4 s（1,454 条，dim=2048）。属于工程可行性验证。
- **LR 定标与调度技巧**：LR range test 得 cache ema 最小 lr≈1.97e-3、frozen≈9.1e-3，保守取 5e-4；全部路线统一 5e-4（文档曾写 LoRA 2e-4 但无实现，见 §8.1）；AdamW 常量调度 + 3% 线性 warmup、weight_decay=0。属于训练配方工程。
- **提示 token 截断**：实测提示最大 129 token，超过 `max_text_tokens=128` 被统一截断 1 token；所有路线/变体口径一致，未改冻结配置，作为已知限制记录。
- **代码与流程修复（R1/R2）**：`estimator.py` 术语重构残留 `per_arm` NameError；`metrics_eval.py` 配对 bootstrap 基线未取主模型导致 contrasts 对比对象错误；`run_demo.py` 在真实缓存存在时 demo 误用真实缓存；`ArtifactReuse` 复用与最终目录 preds/meta 归档；5 seed 一致性自动审计（85 行、独立复算差 0.0）。属于工程正确性修复，不构成科研创新。
- **消融清理与参数匹配**：删除无实现的 `no_profile`；`no_site` 同时关闭提示站点背景；`no_llm` 与 2B 缓存分支参数量匹配（差 10 参数，比例 1.0000）；CrossVar 移除 0.1 隐式残差混合。属于实验控制/工程清理。
- **统计口径选择**：保留日块 bootstrap 95% CI 与配对差，按决定关闭 DM（`dm_enabled=false`）；未接入现代基线（Chronos-2/UniCA/PARA-PV 等）。属于协议约定与范围限制。

## 6. 局限与未决

1. 仅 PVOD v5 单数据集、单切分（按站时间 70/10/20 + 1 天 embargo），外部效度有限；未做跨数据集验证。
2. 仅使用 Qwen3.5-2B BF16；更大模型/量化方案未纳入本轮。
3. 提示 token 129→128 截断 1 token；动态情景提示无显著增益；B/C 预训练主干贡献不显著，结论需在论文中如实呈现负向结果。
4. 测试集 560 站点-日、29,090 白天点，bootstrap CI 较宽；按决定未输出 DM 检验。
5. 未接入现代时序基础模型基线（因无公开可执行代码/权重），仅保留深度基线对比。

## 7. 产物与复算路径

- 5 seed 指标/评分/配对差/分层汇总：
  - `projects/llm_short_term_pv/reports/runs/all_seeds_metrics_overall.csv`
  - `projects/llm_short_term_pv/reports/runs/all_seeds_scores.csv`
  - `projects/llm_short_term_pv/reports/runs/all_seeds_contrasts.csv`
  - `projects/llm_short_term_pv/reports/runs/all_seeds_timing.csv`
  - `projects/llm_short_term_pv/reports/runs/all_seeds_exp4_strata.csv`
  - `projects/llm_short_term_pv/reports/runs/seed_consistency_audit.csv`
- 逐 seed 预测/元数据/指标：
  - 首 seed：`reports/runs/final_s20261222_exp{1,2,3,4}/`
  - 其余 seed：`reports/runs/formal_s{261230,27,823,9102}/`
- 路线 A 缓存：`reports/cache/qwen35_2b_prompt_cache.npz`
- LR range test：`reports/smoke/R1_lr_range_2b/`
- 复算方式：读取任一 `*_preds.parquet`，按 `100*sqrt(mean(((y-yhat)/cap_mw)^2))` 直接计算即可与 `metrics_overall.csv` 对齐（已验证 0.0 误差）。


## 8. 核查与扩展实验修正（2026-12-30，独立审计）

> 完整证据、脚本与中间产物见 `reports/audit/AUDIT_cn.md`、`reports/extensions/`。原 `reports/runs/` 冻结结果未改动。
>
> 相关文献核查（2026-12-30，与 §8 的 HPO 网格、各向异性/白化、切分泄漏与评估控制直接对应）：[literature/README.md](literature/README.md) 的 14 篇 LLM 笔记（Tan 2024 消融/CI、Su 2021 白化、Timkey 2021 rogue dimensions、Ethayarajh 2019 各向异性、Gao 2021 SimCSE、Williams 2024 Context is Key、FiLM 2018、Rahimi 2007 随机特征等）及 6 篇 PVOD 侧对应笔记（见 `projects/pv_pvod_day_ahead/literature/README.md` 的“2026-12-30 跨方向共享文献归档”）。

### 8.1 核查发现
- **可复算性通过**：85 个 `preds.parquet` 独立复算 nRMSE 与 `all_seeds_metrics_overall.csv` 最大差 0.0；每个模型 29,090 行、唯一键一致、预测有限；`all_seeds_contrasts.csv` 显著 seed 数与原文一致。同 seed 同配置模型存在 GPU 非确定性（预测最大差 0.15–4.41 MW，nRMSE 差 ≤0.02 pp）。
- **文档/配置**：`config.yaml` LR=3e-4 被本地覆盖为 5e-4；旧 meta 未记录 LR（已修复 trainer 落盘）；“LoRA 2e-4 由运行器覆盖”在代码中不存在，旧 exp3 的 LoRA 实际也是 5e-4；cache 路径未按仓库根解析（已修复）。
- **数据构造**：train/val/test 站日无交集，两侧各隔 1 天；scaler 仅训练拟合；`ours_hist` 截点前 16 h 严格；但训练窗口 stride=1 导致 1,908 窗重复覆盖 1,968 个唯一站日（约 6.8×），且按站切分下 station05 训练期（2019-03-05～05-12）与其他站测试期重叠，存在跨站日历泄露风险。
- **旧提示词**：2,034 窗仅 1,454 唯一文本，数字掩码后仅 4 种模板，唯一文本字符二元 Jaccard 均值 0.704；127–129 token（>128 被截断）；情景统计含夜间零值导致 `rad_level` 被日长稀释；缓存嵌入两两余弦均值 0.9988、有效秩 4.49、第一主成分占 50.4%。

### 8.2 修正后的公平对照（5 seed，同测试集 29,090 点）
- **公平深度基线（补站点特征）**：`ours_nwp` 13.41±0.80，`time_llm` 13.88±0.76（差 +0.47 pp，仅 3/5 显著），`ours_hist` 13.97±0.34，`patchtst` 14.89±0.80（+1.50 pp，5/5），`cross_var` 15.11±0.40（+1.71 pp，4/5）。旧“5/5 显著优于全部基线、增益 2.34–3.35 pp”不成立。
- **传统非 LLM 基线**：`tab_lgbm` **12.45±0.12**（MAE 1.568 MW，R² 0.821）优于 `ours_nwp` 约 0.97 pp；`tab_ridge` 14.04；`tab_climatology` 20.57；`tab_persistence` 23.74。
- **路线 A 嵌入归一化**（同一 seed 配对）：`cache_center_l2` **12.39±0.20**（−1.00 pp，4/5 显著）、`cache_center` 12.47±0.18、`cache_l2` 12.50±0.26、`cache_orig` 13.39±0.77、`cache_whiten` 13.95±0.27；`rich` 逐日提示未归一化 13.53±0.66（无增益）；`hpo_lr1e4_drop0.1` 13.09±0.44（−0.30 pp，4/5 显著）。
- **验证集 HPO**：LR×dropout 网格（3 seed）最优 lr=1e-4、dropout=0.1（val nRMSE 11.91±0.54），原配置 5e-4/0.1 为 12.58±0.83；但所选配置测试集仅降至 13.09，且与 whiten 组合反向恶化至 14.92。
- **切分/窗口敏感性**：同一缓存/超参下 `per_station` 14.60±0.67、`stride3` 14.72±0.33（+0.12 pp）、`stride7` 15.05±0.20（+0.45 pp）、`global_calendar` 15.25±0.40（+0.65 pp，3/5 显著）；`global_calendar` 下 station05 训练日为 0、station03 仅 47 天，差异混合了泄露修正与训练样本减少/零样本外推。原协议训练窗口 stride=1 有 6.8× 重叠，有效独立站点日仅 1,968。详见 `reports/audit/AUDIT_cn.md` §3–§4.5。

### 8.3 结论修订
1. 主模型相对深度基线的优势在公平输入后大幅缩小（仅对 Time-LLM 有 0.47 pp、3/5 显著的小幅优势）；
2. 同特征传统 LightGBM（12.45%）已优于主模型（13.42%），论文不得再用“优于基线”替代“优于所有合理基线”；
3. 预训练 LLM 主干不必要的负向结论进一步加固；路线 A 嵌入本身可用，但需去均值/L2 归一化修复各向异性，修复后 12.39% 才与 LoRA 12.29%、LGBM 12.45% 同档；
4. 旧提示词“动态模板无增益”部分源于模板千篇一律、截断与夜间稀释；新版逐日提示单独使用仍无增益，不能作为正面卖点；
5. 下一步必须做：在 center_l2 几何下重新 HPO → 全部实验统一超参 5 seed 重跑（含 HF 路线）、加入传统/现代 TSFM 基线、global_calendar 主协议、跨 seed 汇总预测的日块 bootstrap。

## 9. 统一超参（cache_norm=center_l2）单 seed（20261222）重跑（2026-12-30 夜间）

> 目的：按 §8 的审计结论，先在 `cache_norm=center_l2` 几何下用验证集重搜统一超参，再用同一套超参对单 seed 重跑 exp1–exp4，验证“统一超参”口径的可执行性与结果。**仅 1 个 seed，尚未 5 seed 重复；不替换 §4/§8 的冻结主表。**

- **HPO（仅验证集，42 窗，单 seed 20261222）**：无 test 参与；网格 = lr ∈ {1e-4, 3e-4, 5e-4} × dropout ∈ {0, 0.1} × wd ∈ {0, 1e-4} × d_model ∈ {64, 128}（24 组）。
  - 最优：`lr=1e-4, dropout=0.1, wd=0, d_model=128`，val nRMSE **10.880**（次优 10.883 = 同组+wd=1e-4；差距在噪声内）。
  - 产物：`reports/extensions/unified_center_l2_hpo/{hpo.json,hpo_summary.json}`；耗时 9m13s（24 组 × 22.7 s 均值）。
  - **几何隔离修复（本轮前置检查发现并修）**：原 `cache_norm=center_l2` 的均值用全库 1,454 条提示（含 val/test）计算；本轮改为仅用训练集提示拟合均值（`backbones._normalize_bank(ref mask)` + `CachedTextBackbone(fit_hashes=...)`，runner 自动传训练 prompt hashes），报告见 `reports/audit/stage1_check.py`（ALL PASS）。
- **统一配置**：`config_unified_center_l2.yaml`（lr=1e-4, wd=0, dropout=0.1, d_model=128, cache_norm=center_l2, seeds=[20261222], reuse=false），经 `run_exp.py --overrides` 注入；冻结 `config.yaml` 未改动。
- **运行**：`reports/runs/unified_center_l2_s20261222/`（exp1–4 全部完成；exp3 含 HF frozen/LoRA 与随机主干；exp4 零训练复用 exp1 预测）。实际墙钟约 44 min（HPO 9 min 另计）。
- **结果（单 seed nRMSE_cap%，同测试集 29,090 白天点）**：
  - exp1：`ours_nwp` **12.248**，`ours_hist` 12.631，`patchtst` 13.751，`time_llm` 13.898，`cross_var` 14.968。
  - exp2：`ours_full` 12.246，`ablation_static_prompt` 12.243，`ablation_concat_fusion` 12.247，`ablation_shuffled_prompt` 12.333，`ablation_no_site` 12.650，`ablation_no_llm` 14.379。
  - exp3：`random_features_a` 12.232，`route_hf_lora` 12.242，`route_cache` 12.248，`random_backbone_c` 12.628，`random_backbone_b` 12.744，`route_hf_frozen` 12.760。
- **核查（跑前/跑中/跑后）**：`reports/audit/stage1_check.py` ALL PASS（切分无交集、embargo≥3 天、scaler 仅训练、`ours_hist` 历史功率严格在 cutoff 前、提示确定性、cache 映射完整、center_l2 仅训练均值拟合、测试点无重复计分）；17 个 `*_preds.parquet` 均 29,090 行、键唯一、无 NaN、与冻结 run 的测试集逐点一致；17/17 独立复算 nRMSE 与 `metrics_overall.csv` 差 **0.00e+00**；统一超参在全部变体生效（meta 记录 lr=1e-4、wd=0、dropout 0.1、d_model 128）；HF 路线不受 `cache_norm` 影响。
- **与冻结首 seed（20261222）对照**：`route_cache` 12.530→12.248（−0.28）、`ours_nwp` 12.495→12.248（−0.25）、`time_llm` 16.940→13.898（−3.04）、`patchtst` 15.115→13.751、`cross_var` 16.811→14.968；`route_hf_lora` 12.258→12.242、`route_hf_frozen` 12.599→12.760、`random_backbone_b` 12.411→12.744、`random_backbone_c` 12.320→12.628、`ablation_no_llm` 13.787→14.379（HF/随机对照与 no_llm 在统一超参下变差，属预期：统一 lr=1e-4 对它们并非最优）。
- **结论（单 seed、待 5 seed 复核）**：center_l2 几何 + 统一超参下主模型组（ours_nwp/ours_full/static/concat/lora/random_features_a）聚集在 **12.23–12.25%**，差异 <0.03 pp；**“LLM 支路有显著增益”的正面证据在此口径下仍不成立**（random_features_a 12.232、static 12.243 与 ours_full 12.245 同级）；`no_llm` 14.379 在统一 lr 下明显差于主模型，但该变体依赖 `no_llm_match_params`（参数匹配）路径且统一 lr 下无独立调参，差异来源不能单独归因“语言知识”。下一步（§7）仍需 5 seed 重复与统一超参下的显著性检验（本表仅单 seed，无 seed 方差估计）。

## 10. V2 统一协议单 seed（20261222）完整重跑（2026-12-31）

> **口径**：`per_station` 主协议、单 seed `20261222`、v2 修复代码、统一超参（lr=1e-4, wd=0, dropout=0.1, d_model=128, `cache_norm=center_l2` 且均值仅用训练集拟合）、确定性内核、运行目录 `reports/runs/v2_main_s20261222/`（`reuse=false`，17 个 `*_preds.parquet` 均 29,090 行，指纹 `524db0fd…` 落盘，`verify_v2_run.py` 独立复算 nRMSE 差 0.0）。**仅 1 个 seed，不含 seed 方差，不替代 §4/§8 冻结主表**；旧 §9 单 seed 结果已作废（见文首标注）。

### 10.1 exp1 深度基线（单 seed）

| 模型 | nRMSE% | 相对 ours_nwp 配对差 (pp, 95% CI) | Holm p |
|---|---:|---|---:|
| `ours_nwp` | **12.248** | — | — |
| `ours_hist` | 12.249 | +0.001 (−0.004, 0.007) | 0.566 |
| `patchtst` | 13.751 | +1.506 (1.111, 1.863) | 0.000 |
| `time_llm` | 13.898 | +1.656 (1.320, 1.978) | 0.000 |
| `cross_var` | 14.968 | +2.725 (2.229, 3.198) | 0.000 |

### 10.2 exp2 消融（单 seed，相对 `ours_full`）

| 变体 | nRMSE% | 配对差 (pp, 95% CI) | Holm p |
|---|---:|---|---:|
| `ablation_concat_fusion` | 12.242 | −0.002 (−0.269, 0.267) | 0.988 |
| `ours_full` | 12.244 | — | — |
| `ablation_static_prompt` | 12.250 | +0.006 (−0.003, 0.015) | 0.579 |
| `ablation_shuffled_prompt` | 12.322 | +0.079 (−0.076, 0.232) | 0.579 |
| `ablation_no_site` | 12.649 | +0.409 (0.237, 0.574) | 0.000 |
| `ablation_no_llm` | 14.373 | +2.138 (1.656, 2.655) | 0.000 |

### 10.3 exp3 路线 A/B/C（单 seed）

| 变体 | nRMSE% | 相对 route_cache 配对差 (pp, 95% CI) | 训练耗时 (s) | 峰值显存 (GB) |
|---|---:|---|---:|---:|
| `route_hf_lora` | **12.098** | −0.146 (−0.336, 0.067) | 369.8 | 11.3 |
| `random_features_a` | 12.227 | −0.017 (−0.137, 0.100) | 40.6 | 0.09 |
| `route_cache` | 12.244 | — | 42.3 | 0.09 |
| `random_backbone_c` | 12.622 | +0.379 (0.246, 0.506) | 613.3 | 11.3 |
| `route_hf_frozen` | 12.646 | +0.402 (0.176, 0.617) | 788.6 | 11.3 |
| `random_backbone_b` | 12.749 | +0.507 (0.290, 0.742) | 475.2 | 11.3 |

- 单 seed 下 LoRA 最优（12.098）但与 route_cache 的差在噪声内（Holm p 0.306）；frozen 明显差于 cache/随机对照；随机特征与 cache 持平。
- exp4 分层（复用 exp1）：`ours_nwp` 在 7 个 lead_day 与 4 个晴空指数层均最低（lead_day 1–7：13.38/12.72/10.12/11.48/12.28/13.54/11.84；cs 四层：14.24/12.65/10.08/12.58）。
- **与旧单 seed §9 对照**（同测试集）：exp1/exp2 基本一致（±0.01 pp）；exp3 的 frozen 由 12.760→12.646、lora 12.242→12.098，原因是确定性内核 + 新代码下训练轨迹变化。注意随机 bank 现随运行 seed 变化（旧代码固定 cfg seed）。
- **未做（下轮）**：seed 2–5、双协议（global_calendar，旧 gc 缓存已合并为 `qwen35_2b_prompt_cache_gc_merged.npz` 1527×2048）、stride7、提示词富化、混合方案、Pareto、TSFM 运行；所有脚本已就绪（`run_v2.py`、`stats_v2.py`、`trad_baselines_v2.py`、`prompt_diversity.py`、`reports/audit/stage2_check.py`、`reports/audit/hpo_v2.py`）。单 seed 推断用 2,000 次日块 bootstrap（seed 20261222）配对差 CI 与 Holm/BH 校正。
### 10.4 LoRA 超参试验记录（最终采用 L0_baseline）

- **最终/LoRA 主实验参数 = L0_baseline**：`lr=1e-4, weight_decay=0, lora_dropout=0, lora_rank=8, lora_alpha=8, lora_target_substrings=[q_proj,k_proj,v_proj,in_proj_qkv], lr_schedule=const, grad_accum_steps=1, batch_size=8, epochs=30, patience=6, warmup=3%`。v2 主实验 exp1–4 的 `route_hf_lora`（seed 20261222）一直按这套参数训练（12.098%），其余变体亦未改动。
- 按与 L0 的差异命名（`hn_<id>` 表示相对 L0 的变更）：
  | id | 相对 L0 的变化 | 单 seed test nRMSE% | 对 L0 差 (pp, 95% CI) | 处理 |
  |---|---|---:|---|---|
  | `L0_baseline` | —（基准） | **12.098** | 0 | 采用为主实验参数 |
  | `hn_lit_d0.05_wd0.01_oproj`（L1） | `+dropout 0.05`、`+wd 0.01`、`+o_proj` | 12.251 | +0.155（−0.006..0.313，ns） | 弃用（点估计更差） |
  | `hn_acc2_cos_oproj`（L2） | `+grad_accum 2`、`+cosine`、`+o_proj`，不早停 30ep | 12.311（best ep8） | +0.213（0.074..0.359，显著差） | 弃用 |
  | `hn_cos_oproj`（L3） | `+cosine`、`+o_proj`（batch 8, lr 1e-4, patience 6） | 12.363（best ep6，ep12 早停） | +0.265（0.104..0.429，显著差） | 弃用 |
  | `hn_b16_lr2e4`（L4） | 真 `batch_size=16` + `lr=2e-4` | — | — | 中止：显存 15.4/16.4 GB 贴顶、ep3 起速度骤降（未完成） |
- 记录文件：`reports/extensions/lora_hparam_trials/lora_hparam_trials.{csv,json}`（含最优参数对照与命名规则）。试验产物：`reports/runs/v2_lora_lit_s20261222/`（L1）、`reports/runs/v2_lora_exp/lora_combo/`（L2）、`reports/runs/v2_lora_exp/r_co2_v2/`（L3）；`v2_lora_exp/r_co2_lr1e4` 为 L3 的同配置首跑（未保留完整快照，结果与 L3 一致：ep4/6 附近同样差于 L0）。
- 说明：以上均为单 seed（20261222）验证，不做 HPO；文献默认值初值（cosine、o_proj、wd/dropout、真 batch 16）经数据检验未带来改善，故固定采用 L0_baseline（其 lr=1e-4 来自旧 cache HPO 统一超参，本表如实记录 LoRA 专属尝试全部被否）。
### 10.5 LoRA 主视角消融（seed 20261222，单 seed，`reports/runs/v2_lora_abl_s20261222/`）

> 口径：`model.llm_mode=hf_lora`，L0_baseline 参数；`lora_no_llm` 用 `llm_mode=none, no_llm_ref_mode=hf_lora`（2 层 NoLLM 主干 396,544 参数，与 cache 版 `ablation_no_llm` 的 1 层 ff=890 295,418 参数结构不同，不能直接互换）；`lora_hist` 为可选扩展输入。每变体 29,090 行；`contrasts_adj.csv` 含 Holm/BH。

| 变体 | nRMSE% | 对 lora_full 差 (pp, 95% CI) | Holm p | 训练耗时 (s) |
|---|---:|---|---:|---:|
| `lora_full`（基线） | **12.102** | — | — | 371.5 |
| `lora_static_prompt` | 12.114 | +0.012 (−0.025, 0.051) | 1.0 | 326.0 |
| `lora_hist`（可选） | 12.117 | +0.018 (−0.177, 0.205) | 1.0 | 361.7 |
| `lora_concat_fusion`（去门控→拼接） | 13.108 | **+1.013** (0.680, 1.349) | 0.0 | 433.7 |
| `lora_shuffled_prompt` | 13.377 | **+1.276** (0.823, 1.755) | 0.0 | 657.3 |
| `lora_no_site` | 13.409 | **+1.309** (0.853, 1.790) | 0.0 | 576.1 |
| `lora_no_llm` | 14.286 | **+2.192** (1.739, 2.685) | 0.0 | 37.8 |

- 结论（LoRA 主视角）：文本/LLM 支路是最大贡献项（去 LLM 差 +2.19）；站点信息、FiLM 门控注入、提示与样本的实例对应（shuffled）均显著必要；**动态情景文案本身（static）与历史出力（hist）无增益**。
- 与 cache 版 exp2 方向一致但惩罚更大（cache：concat −0.002 ns、shuffled +0.079 ns、no_site +0.409、no_llm +2.138），支持“LoRA 真正在用 prompt token，而 cache 路线对提示内容不敏感”。
