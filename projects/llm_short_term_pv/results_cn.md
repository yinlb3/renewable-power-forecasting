# 基于 LLM 情景条件的短期光伏功率预测：当前结果与结论（唯一结果文档）

> **当前有效口径（2026-12-31 收口）**：本文件只记录第二轮 **v2 统一协议**的有效结果，默认主模型为方案C（LoRA 适配 Qwen3.5-2B 的情景条件编码）。
> - 固定随机种子 `20261222` 仅用于工程复现，**不作为多 seed 结论前提**；论文正文不出现随机种子表述。
> - 历史轮次（已作废的第一轮 5 seed、2026-12-30 审计旧表、作废的 `unified_center_l2` 单 seed）与撤回记录统一归档在 [../../ARCHIVE_cn.md](../../ARCHIVE_cn.md)，本文件不再混排、不再引用。
> - 实验设计见 [research_plan_cn.md](research_plan_cn.md)，子项目入口见 [README.md](README.md)。
> - 产物存放遵循现行规则：`reports/` 下新文件默认留在本地不进 Git；当前仍被 Git 跟踪的汇总 CSV/JSON 为本节所列现行结果与关键试验溯源文件。

## 1. 数据、协议与验证状态

- 数据：公共数据集 PVOD v5，10 站、15 min、2018-07 至 2019-06；预测窗口为未来 7 天（672 步、168 h）。
- 切分：按各站时间顺序 70%/10%/20% 划分，相邻划分隔离 96 步（1 天）；训练/验证/测试分别为 1,908、42、84 个窗口，对应验证/测试站点-日为 264 与 560，测试集白天评价点为 **29,090**。
- 统一训练超参：`d_model=128`、4 头、2 层、dropout=0.1、`lr=1e-4`、`weight_decay=0`、batch=8、epochs 上限 30、patience=6；方案A 的离线嵌入归一化 `cache_norm=center_l2`（均值仅由训练集提示拟合）。
- 验证与可复算：运行目录 `reports/runs/v2_main_s20261222/`（`reuse=false`，配置/数据指纹落盘）。`verify_v2_run.py` 对 17 个模型独立复算 nRMSE 与记录值差 0.0，17/17 通过；`stage2_check.py` 17/17 通过（结果存于 `reports/audit/stage2_check.json`）。

## 2. 主实验结果（`v2_main_s20261222`，seed 20261222）

### 2.1 实验 1：深度基线对比

| 模型 | nRMSE% | 相对 `ours_nwp` 配对差 (pp, 95% CI) | Holm p |
|---|---:|---|---:|
| `ours_nwp`（方案A 主模型） | **12.248** | — | — |
| `ours_hist`（加历史出力） | 12.249 | +0.001（−0.004, 0.007） | 0.566 |
| `patchtst` | 13.751 | +1.506（1.111, 1.863） | <0.001 |
| `cross_var` | 14.968 | +2.725（2.229, 3.198） | <0.001 |
| `time_llm`（原型重编程） | 13.898 | +1.656（1.320, 1.978） | <0.001 |

说明：`time_llm` 是本文实现的**无预训练 LLM 原型重编程基线**（16 个可学习原型 + 1 层 Transformer，约 2.73M 参数），**不是 Time-LLM 原文实现**，已从论文全部剔除；此处仅保留实验原始记录备查。`patchtst` 与 `cross_var` 也是本文统一协议下的无 LLM 简化实现，非官方代码复现。

### 2.2 实验 2：方案A（离线缓存编码）下的消融

| 变体 | nRMSE% | 相对 `ours_full` 配对差 (pp, 95% CI) | Holm p |
|---|---:|---|---:|
| `ours_full` | 12.244 | — | — |
| `ablation_concat_fusion` | 12.242 | −0.002（−0.269, 0.267） | 0.988 |
| `ablation_static_prompt` | 12.250 | +0.006（−0.003, 0.015） | 0.579 |
| `ablation_shuffled_prompt` | 12.322 | +0.079（−0.076, 0.232） | 0.579 |
| `ablation_no_site` | 12.649 | +0.409（0.237, 0.574） | <0.001 |
| `ablation_no_llm` | 14.373 | +2.138（1.656, 2.655） | <0.001 |

在方案A（嵌入冻结缓存）下，静态提示、打乱提示与拼接融合变化很小，模型对方案A 的提示文本内容本身不敏感。这一对照仅说明离线冻结特征接口的特性，**不代表 LoRA 方案的行为**（见 §4）。

### 2.3 实验 3：三种 LLM 使用方案与随机对照

| 变体 | nRMSE% | 相对 `route_cache` 配对差 (pp, 95% CI) | 训练耗时 (s) | 峰值显存 (GB) |
|---|---:|---|---:|---:|
| `route_hf_lora`（方案C） | **12.098** | −0.146（−0.336, 0.067） | 369.8 | 11.3 |
| `random_features_a` | 12.227 | −0.017（−0.137, 0.100） | 40.6 | 0.09 |
| `route_cache`（方案A） | 12.244 | — | 42.3 | 0.09 |
| `random_backbone_c`（随机主干 + LoRA） | 12.622 | +0.379（0.246, 0.506） | 613.3 | 11.3 |
| `route_hf_frozen`（方案B） | 12.646 | +0.402（0.176, 0.617） | 788.6 | 11.3 |
| `random_backbone_b`（随机主干冻结） | 12.749 | +0.507（0.290, 0.742） | 475.2 | 11.3 |

补充配对检验（基于同一组单 seed 测试预测，2,000 次日块重抽样）：
- 方案B 相对方案C（LoRA）：nRMSE 高 **0.547** pp（12.646% vs 12.098%），差值波动范围 0.253～0.828 pp（大于 0），Holm p=0.004。
- 方案A 相对方案C：nRMSE 高 **0.146** pp，差值波动范围 −0.067～0.336 pp（跨 0，Holm p=0.459）。选方案C 作默认模型的依据是点估计最低、训练快于方案B、免维护离线缓存，且随机对照显示 LoRA 能更好调用预训练先验（见下）。
- 随机初始化主干对照揭示了适配通道的作用：在方案A 下换随机提示向量（12.227% vs 12.244%）与在方案B 下换随机冻结主干（12.749% vs 12.646%，差 0.103 pp、波动范围 −0.070～0.282 跨 0）都没有拉开差距；而在 **LoRA 下，随机初始化主干比预训练主干高 0.523 pp（12.622% vs 12.098%，波动范围 0.263～0.777 pp，均大于 0）**，且两者可训练参数量完全一致（2,518,657）。

### 2.4 实验 4：分层表现（方案A 主模型 `ours_nwp`，零训练复用 exp1）

`ours_nwp` 在 7 个预测日分层 nRMSE% 为 13.38 / 12.72 / 10.12 / 11.48 / 12.28 / 13.54 / 11.84，在 4 个晴空指数层为 14.24 / 12.65 / 10.08 / 12.58；该分层基于方案A 主模型，不是 LoRA 主模型的分层结果（LoRA 在全部 7 个预测日相对 PatchTST、CrossVar 均为最低，见主报告与论文稿）。

## 3. LoRA 超参定论（采用 `L0_baseline`）

主实验 LoRA 固定参数：`lr=1e-4, weight_decay=0, lora_dropout=0, rank=8, alpha=8, target=[q_proj, k_proj, v_proj, in_proj_qkv], lr_schedule=const, grad_accum=1, batch=8, epochs≤30, patience=6, warmup 3%`。

| 试验 | 相对 L0 的变化 | 测试 nRMSE% | 对 L0 差 (pp, 95% CI) | 处理 |
|---|---|---:|---|---|
| `L0_baseline` | 基准（12.098） | **12.098** | 0 | 采用 |
| L1（`hn_lit_d0.05_wd0.01_oproj`） | `+dropout 0.05`、`+wd 0.01`、`+o_proj` | 12.251 | +0.155（−0.006, 0.313） | 弃用（点估计更差） |
| L2（`hn_acc2_cos_oproj`） | `+grad_accum 2`、`+cosine`、`+o_proj` | 12.311 | +0.213（0.074, 0.359） | 弃用 |
| L3（`hn_cos_oproj`） | `+cosine`、`+o_proj` | 12.363 | +0.265（0.104, 0.429） | 弃用 |
| L4（`hn_b16_lr2e4`） | 真 batch 16 + lr 2e-4 | — | — | 显存贴顶中止 |

汇总记录保留在 Git 跟踪文件 `reports/extensions/lora_hparam_trials/lora_hparam_trials.{csv,json}`，对应运行元数据位于 `reports/runs/v2_lora_lit_s20261222/` 与 `reports/runs/v2_lora_exp/`。

## 4. LoRA 主模型消融（`v2_lora_abl_s20261222`，方案C）

下表为该消融批次的原始汇总（基准 `lora_full` 为 12.102%）。论文稿为保持主表一致，将“完整模型”基准统一取主批次的 `route_hf_lora`（12.098%），下表括号内标注相对统一基准的差值：

| 变体 | nRMSE% | 对 `lora_full` (12.102%) 差 (pp, 95% CI) | Holm p | 训练耗时 (s) | 对统一 12.098% 差 (pp) |
|---|---:|---|---:|---:|---:|
| `lora_full`（消融批次基准） | **12.102** | — | — | 371.5 | +0.004 |
| `lora_static_prompt` | 12.114 | +0.012（−0.025, 0.051） | 1.0 | 326.0 | +0.016 |
| `lora_hist` | 12.117 | +0.018（−0.177, 0.205） | 1.0 | 361.7 | +0.019 |
| `lora_concat_fusion` | 13.108 | +1.013（0.680, 1.349） | <0.001 | 433.7 | +1.010 |
| `lora_shuffled_prompt` | 13.377 | +1.276（0.823, 1.755） | <0.001 | 657.3 | +1.279 |
| `lora_no_site` | 13.409 | +1.309（0.853, 1.790） | <0.001 | 576.1 | +1.311 |
| `lora_no_llm` | 14.286 | +2.192（1.739, 2.685） | <0.001 | 37.8 | +2.188 |

口径与结论说明：
- `lora_no_llm` 用 `llm_mode=none` 与 `no_llm_ref_mode=hf_lora`（2 层普通 Transformer 直接处理数值隐表示，约 39.65 万额外参数，替代结构合计可训练参数约 88.3 万，与 LoRA 全模型 251.9 万不等），因此“去情景编码”代表整条文本条件通路移除，而非严格等参数对照。非参数堆叠的证据来自参数量更高的 `patchtst`（约 286 万参数）仍为 13.751%。
- 结论：在 LoRA 主模型上，文本条件编码模块、站点条件、零初始化门控 FiLM 注入以及提示与样本的正确对应都至关重要；而静态提示（保留场站背景、去掉动态统计数字）与历史出力未带来额外收益。

## 5. 非深度基线与论文引用口径

- 实验记录（本地运行，输出在 `reports/extensions/trad_v2_per_station/`，本地保留不入 Git）：`trad_baselines_v2.py --protocol per_station` 在相同划分与 29,090 测试点上评估 Ridge、LightGBM、气候态、持续性。nRMSE 5 seed 均值为：Ridge 14.039%、LightGBM 12.449±0.122%（seed 20261222 单跑为 12.522%）、气候态 20.573%、持续性 23.736%。
- **论文稿当前口径**：主稿已调整为不采用 LightGBM（其试验结果保留备查）；论文中传统基线仅保留 Ridge（14.039%）、气候态（20.573%）与持续性（23.736%），深度基线为本文实现的 PatchTST（13.751%）与 CrossVar（14.968%）。主稿表1/表3/表4 的 LoRA 数值统一为 **12.098%**，准确率 η = 100% − nRMSE（87.902%），站-日准确率 ≥80% 合格率 93.214%。

## 6. 当前保留在 Git 的汇总文件与复算

- 主结果汇总：`reports/runs/v2_main_s20261222/`（指标、配对差、分层与运行 meta）。
- LoRA 消融与超参试验汇总：`reports/runs/v2_lora_abl_s20261222/`、`reports/runs/v2_lora_lit_s20261222/`、`reports/runs/v2_lora_exp/*/run_meta.json`、`reports/extensions/lora_hparam_trials/`、`reports/extensions/v2_hpo/`。
- 验证脚本与结果：`reports/audit/stage2_check.py`、`reports/audit/stage2_check.json`、`reports/audit/verify_v2_run.py`、`reports/audit/hpo_v2.py`（保留在 `reports/` 下但属 Git 跟踪状态）。

```bash
# 独立复算主运行（17 个模型）
python -X utf8 projects/llm_short_term_pv/reports/audit/verify_v2_run.py \
    --run-dir projects/llm_short_term_pv/reports/runs/v2_main_s20261222

# 阶段检查（17 项）
python -X utf8 projects/llm_short_term_pv/reports/audit/stage2_check.py
```
