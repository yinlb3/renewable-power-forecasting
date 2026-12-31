# 历史与撤回实验归档（仅备查，不作为当前结论引用）

> **性质声明**：本文件是全仓**唯一的历史与撤回信息归档文档**，集中收录已被取代或作废的实验协议、指标、审计记录、撤回诊断与历史筛选过程，供未来溯源查询。
> **禁止引用规则**：本文件中的任何数值、结论与排名均**不得**作为当前论文或报告的有效结果引用；当前有效结果一律以下列文档为准：
> - 根入口：[README.md](README.md)（英文）/ [README_cn.md](README_cn.md)（中文）
> - PVOD 日前主报告：[projects/pv_pvod_day_ahead/report_cn.md](projects/pv_pvod_day_ahead/report_cn.md)
> - LLM 光伏子项目原 7 天计划（已撤回）：[projects/llm_short_term_pv/research_plan_cn.md](projects/llm_short_term_pv/research_plan_cn.md)（原 `results_cn.md` 与 v2 汇总文件已移出 Git 并打包至仓外本地归档目录，原件经回收站清理）
>
> **存储说明**：历史轮次旧汇总 CSV/JSON 从 Git 索引移出后，早期轮次原文件曾留在本地 `projects/*/reports/`；2026-12-31 撤回 v2 7 天口径时，相关运行结果、缓存与 v1–v3 手稿已统一打包至仓外 `rpf_local_archive` 目录（不入 Git），工作区内原文件已移入回收站。已提交到远端的历史版本仍可通过 Git 提交历史回溯。

---

## 一、LLM 光伏子项目：历史轮次与作废结果

### 1.0 第二轮 v2 7 天统一协议撤回记录（2026-12-31 撤回）

- **撤回对象**：`per_station` 协议、`d_model=128`、`lr=1e-4`、LoRA `L0_baseline`（r=8、α=8）的 7 天（672 时段）全部实验结果，包括主模型原报告 nRMSE 12.098%、方案A 12.244%、方案B 12.646% 及全部对应消融、随机对照和 L1–L3 超参结果，对应 `results_cn.md` 与 `v2_main_s20261222` 等运行汇总。
- **撤回原因**：① 原 7 天数值输入把连续 7 个目标日各自的日前 NWP（各来自 `D_d−2` 12 UTC 起报）拼接成一条序列，不是预测发起时刻单次起报的连续 168 h 预报，窗口第 2～7 天引入了预测发起时尚未起报发布的 NWP；② 历史出力消融组在第 5～7 天滞后特征全为 0；③ 原提示词超 128 词元被硬截断，多数样本只保留开头部分。该任务口径已被用户裁决退回 PVOD 支持的日前 1 天尺度。
- **处理方式**：7 天 v2 结果 CSV/JSON 移出 Git 跟踪并归档，本地工作稿 `论文_v1`～`论文_v3` 打包后移入回收站；新版手稿另存 `论文_v4`（本地工作文件，不入 Git）。

### 1.1 第一轮 5 seed 冻结协议与执行记录（2026-12-30 完成，2026-12-31 整体作废）

作废决定：第一轮采用 `d_model=64`、`cache_norm=none`、`lr=5e-4` 的 5 seed 协议，经审计发现基线输入不公平、提示嵌入各向异性、旧缓存均值泄漏与随机对照实现缺陷，于 2026-12-31 由用户决定整体作废，仅作历史留档。

| 项目 | 第一轮冻结值 |
|---|---|
| Seed 列表 | `20261222`、`261230`、`27`、`823`、`9102`（5 个 seed 全部完成） |
| 模型结构 | `d_model=64`、4 头、2 层、dropout=0.1、patch 24/24、soft prompt 8、`gate_init=0`、门控 FiLM 融合 |
| 温度尺度 | `cov_scales` 第 3 项 = 40.0（电池温度同尺度） |
| 情景阈值 | `rad_low=0.1937`、`rad_high=0.2527`、`var_high=1.5592`、`ramp_high=0.0897`（训练段 1,908 窗口分位数） |
| 实验 4 分层边界 | `cs_strata_edges=[0.0, 0.2858, 0.5744, 0.6856, 1.5]` |
| 优化器与调度 | AdamW，常量学习率 + 3% 线性 warmup，`weight_decay=0.0`，梯度裁剪 1.0 |
| 学习率 | 全部方案统一 5e-4（LR range 测试 cache ema 最小 lr≈1.97e-3、frozen≈9.1e-3 后取保守值；文档曾误写“LoRA 2e-4”，代码中并无该覆盖，旧 LoRA 实际也是 5e-4） |
| LoRA | r=8、α=8、dropout=0、目标层 `q_proj/k_proj/v_proj/in_proj_qkv` |
| 批大小与轮数 | batch=8、eval_batch=32、epochs=30、patience=6、BF16、gradient checkpointing 开启 |
| 主指标 | `nrmse_cap_pct`（白天点，容量归一化）；DM 检验按决定关闭（`dm_enabled=false`） |
| 输入与窗口 | 672 步 7 个 NWP 变量（`x_dim=18`）+ 8 维站点特征；按站时间顺序 70/10/20 切分 + 96 步（1 天）隔离带；训练/验证/测试分别为 1,908 / 42 / 84 个 7 天窗口，验证/测试对应 264 / 560 站点-日（29,090 个白天点） |

第一轮执行耗时参考（RTX 4080 SUPER 16 GB）：提特征（1,454 条唯一提示）51.4 s；首 seed exp1/exp2/exp3/exp4 分别 1m41s / 2m43s / 29m33s / 秒级；其余 4 个 seed 串行共 2 h 51 min；HF 变体峰值显存约 11.3 GB。

### 1.2 第一轮 5 seed 原始结果与当时结论（旧口径，禁止直接引用）

以下表格来自原 `results_cn.md` §1–§7，保留原始数值供查询。当时结论随后被 §1.3 审计大幅修正（特别是深度基线原实现缺少站点特征，导致“5/5 seed 优于全部深度基线”的结论不成立）。

**5 seed 运行一致性核查**：85 个预测文件（5 seed × 17 模型）独立复算 nRMSE 与 `all_seeds_metrics_overall.csv` 最大绝对差 0.0；每模型行数与唯一键均为 29,090；`reused=false`。首 seed 分实验运行后由 `ArtifactReuse` 汇总，其余 4 seed 在同一目录顺序执行 exp1→exp4。

**5 seed 评分与效率表**（`accuracy_score = 100×实验内最小均值nRMSE/本模型均值nRMSE`；`stability_score = 100×(1−std/均值)`；`efficiency_score = 100×实验内最小训练耗时/本模型训练耗时`）：

| 实验 | 模型 | nRMSE 均值±std (%) | MAE (MW) | R² | 平均排名 | 精度分 | 稳定分 | 效率分 | 训练均值 (s) | 峰值显存 (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `ours_nwp` | 13.42±0.78 | 1.71 | 0.80 | 1.4 | 100.0 | 94.2 | 40.6 | 37.5 | 0.06 |
| 1 | `ours_hist` | 13.99±0.34 | 1.78 | 0.78 | 1.6 | 95.9 | 97.6 | 64.4 | 23.6 | 0.06 |
| 1 | `time_llm` | 15.75±0.80 | 2.07 | 0.72 | 3.8 | 85.2 | 94.9 | 100.0 | 15.2 | 0.04 |
| 1 | `patchtst` | 15.87±0.81 | 2.11 | 0.72 | 3.6 | 84.5 | 94.9 | 73.2 | 20.8 | 0.04 |
| 1 | `cross_var` | 16.76±0.44 | 2.24 | 0.69 | 4.6 | 80.0 | 97.4 | 78.6 | 19.4 | 0.03 |
| 2 | `ablation_concat_fusion` | 12.59±0.34 | 1.58 | 0.82 | 1.0 | 100.0 | 97.3 | 86.1 | 24.9 | 0.07 |
| 2 | `ablation_static_prompt` | 13.41±0.74 | 1.70 | 0.80 | 2.4 | 93.8 | 94.5 | 57.1 | 37.6 | 0.06 |
| 2 | `ours_full` | 13.41±0.77 | 1.71 | 0.80 | 3.0 | 93.9 | 94.3 | 56.6 | 37.9 | 0.06 |
| 2 | `ablation_shuffled_prompt` | 13.99±0.54 | 1.81 | 0.78 | 5.2 | 89.9 | 96.1 | 94.6 | 22.7 | 0.06 |
| 2 | `ablation_no_llm` | 14.04±0.21 | 1.80 | 0.78 | 4.6 | 89.7 | 98.5 | 93.8 | 22.9 | 0.11 |
| 2 | `ablation_no_site` | 14.20±0.28 | 1.83 | 0.77 | 4.8 | 88.6 | 98.1 | 100.0 | 21.5 | 0.06 |
| 3 | `route_hf_lora` | 12.29±0.09 | 1.55 | 0.83 | 1.4 | 100.0 | 99.3 | 3.6 | 427.8 | 11.32 |
| 3 | `random_backbone_b` | 12.32±0.08 | 1.55 | 0.83 | 1.8 | 99.7 | 99.4 | 4.0 | 385.7 | 11.30 |
| 3 | `random_backbone_c` | 12.42±0.08 | 1.58 | 0.82 | 2.8 | 98.9 | 99.4 | 3.5 | 434.4 | 11.32 |
| 3 | `random_features_a` | 12.67±0.15 | 1.60 | 0.82 | 4.6 | 97.0 | 98.8 | 100.0 | 15.3 | 0.06 |
| 3 | `route_hf_frozen` | 12.76±0.21 | 1.61 | 0.82 | 4.8 | 96.3 | 98.4 | 1.9 | 805.9 | 11.30 |
| 3 | `route_cache` | 13.42±0.77 | 1.71 | 0.80 | 5.6 | 91.6 | 94.3 | 42.5 | 35.9 | 0.06 |

**exp1 深度基线（原实现未给基线补站点特征，后被推翻）**：`ours_nwp` 13.42±0.78，`ours_hist` 13.99±0.34（相对差 +0.57±1.07），`time_llm` 15.75±0.80（+2.34±1.24），`patchtst` 15.87±0.81（+2.46±1.07），`cross_var` 16.76±0.44（+3.35±0.89）。

**exp2 消融（相对 `ours_full`）**：`ablation_concat_fusion` 12.59±0.34（−0.82±0.66，4/5 显著为优），`ablation_static_prompt` 13.41±0.74（+0.01±0.06），`ours_full` 13.41±0.77，`ablation_shuffled_prompt` 13.99±0.54（+0.59±0.57），`ablation_no_llm` 14.04±0.21（+0.63±0.64），`ablation_no_site` 14.20±0.28（+0.80±0.78）。

**exp3 方案 A/B/C 与随机对照（相对 `route_cache`）**：`route_hf_lora` 12.29±0.09（−1.13±0.72），`random_backbone_b` 12.32±0.08（−1.10±0.78），`random_backbone_c` 12.42±0.08（−1.00±0.71），`random_features_a` 12.67±0.15（−0.76±0.81），`route_hf_frozen` 12.76±0.21（−0.67±0.77），`route_cache` 13.42±0.77。

**exp4 分层（5 seed 均值 nRMSE%）**：
- lead_day 1–7 的 `ours_nwp` 依次为 14.83 / 14.22 / 11.60 / 12.51 / 13.24 / 14.11 / 13.04；PatchTST 17.47 / 17.19 / 13.86 / 14.57 / 15.74 / 16.07 / 15.73；CrossVar 18.43 / 17.99 / 15.45 / 16.26 / 16.45 / 16.65 / 15.56；`time_llm` 17.78 / 16.99 / 13.57 / 14.60 / 15.17 / 16.51 / 14.84；`ours_hist` 15.37 / 15.12 / 12.36 / 12.90 / 13.74 / 14.82 / 13.19。
- 4 个晴空指数层 `(0,0.286]`、`(0.286,0.574]`、`(0.574,0.686]`、`(0.686,1.5]` 的 `ours_nwp` 为 14.33 / 13.19 / 11.30 / 15.30。

**当时创新性评分（后被审计修正，仅作历史记录）**：按 `综合分 = 0.4×创新性 + 0.3×证据强度 + 0.2×效应量 + 0.1×完整性` 曾把“5 seed 优于深度基线”评为第 1（4.60 分），把“预训练主干非主因”（4.40 分）、“离线预训练嵌入收益不稳定”（3.90 分）、“条件通路存在与匹配有贡献但动态模板无增益”（3.85 分）列于其后。当时文档已指出随机主干 `random_backbone_b/c` 与预训练 frozen/LoRA 接近、路线 A 随机特征均值优于缓存。

**早期工程修复记录（R1/R2）**：修复 `estimator.py` 的 `per_arm` 残留 NameError、`metrics_eval.py` 配对 bootstrap 基线对象错误、`run_demo.py` 在真实缓存存在时误用真实缓存的问题；`no_llm` 参数匹配（276,279 vs `ours_full` 276,289，差 10 参数）；CrossVar 移除 0.1 隐式残差混合。

### 1.3 2026-12-30 独立审计发现与修正后对照（合并自原 `AUDIT_cn.md` 与 `results_cn` §8）

**1. 实现与文档不一致（审计后已修）**
- `config.yaml` 学习率为 3e-4、本地覆盖为 5e-4；旧 `meta.json` 未落盘学习率（后已在 `src/trainer.py` 补记 `learning_rate` 等字段）。
- “LoRA 2e-4 由运行器覆盖”在代码中不存在，旧 LoRA 实际也是 5e-4。
- `runner.py` 未用 `resolve_path` 解析 `cache_npz_path`（非根目录运行会找不到缓存），已修复。
- **旧 exp1 深度基线公平性缺陷**：原 `patchtst/cross_var/time_llm` 只吃 18 维数值序列、没有站点特征向量，而 `ours` 有 8 维站点特征。审计为三者加入同源站点投影 `Linear(site_dim, d)` 并 5 seed 重跑。
- 审计时模型参数量：旧 `ours_full` 276,289、`no_llm` 276,279；HF frozen/LoRA 在旧 `d_model=64` 下分别为 292,673 / 2,012,993；`patchtst` 1,332,576、`cross_var` 917,856、`time_llm` 1,300,256。

**2. 数据与提示词核查发现**
- **训练窗口重叠**：`stride=1` 下 1,908 个 7 天训练窗口对应 13,356 个站日槽位，仅覆盖 **1,968 个唯一站日**（重复约 6.8 倍）；相邻窗口共享 6/7 天（不直接泄露到不重叠的验证/测试，但影响样本独立性语义）。
- **跨站日历重叠**：按各站自身时间 70/10/20 切分导致 `station05` 训练期为 2019-03-05～05-12，与其他站测试期（最早 2019-04-06 起）日历重叠；`station03` 训练期到 2019-04-27。各站测试期跨度不一致（04-06～05-25）。
- **旧提示词多样性低与截断**：2,034 个窗口仅 1,454 条唯一文本（28.5% 重复）；数字掩码后仅 **4 种模板**；字符二元组 Jaccard 均值 0.704；token 长度 127–129，在 `max_text_tokens=128` 下统一截断 1 token。
- **统计被夜间零值稀释**：`regime_stats` 对 672 步（含夜间辐照≈0）求均值/方差，`rad_level` 被夜长稀释约一半，阈值 0.1937/0.2527 绑定季节/日长。
- **缓存嵌入几何坍缩**：1,454×2048 缓存向量两两余弦均值 **0.9988**（std 0.0007），有效秩 **4.49**，第一主成分占 50.4% 方差。这解释了为何各向同性随机单位向量（`random_features_a`）反而能取得相近或更好精度。后续 `prompt_diversity` 复核：per_station 1,454 唯一/4 模板/余弦 0.9988/有效秩 4.49；global_calendar 1,362/4/0.9988/4.51；rich 2,034/594/0.9954/8.56。
- **非确定性内核**：审计时同 seed 同配置的 `ours_nwp` 两次运行预测最大差 0.15–4.41 MW（nRMSE 差 ≤0.02 pp），源于未开启确定性内核。

**3. 公平深度基线（补齐站点特征后，5 seed，29,090 测试点）**

| 模型 | 旧 exp1 nRMSE (%) | 公平版 nRMSE (%) | 公平版相对 ours_nwp 配对差 (pp) | 显著 seed 数 |
|---|---:|---:|---:|---:|
| `ours_nwp` | 13.42±0.78 | **13.41±0.80** | — | — |
| `time_llm`（原型重编程） | 15.75±0.80 | 13.88±0.76 | +0.47±0.81 | 3/5 |
| `ours_hist` | 13.99±0.34 | 13.97±0.34 | +0.57±1.08 | 4/5 |
| `patchtst` | 15.87±0.81 | 14.89±0.80 | +1.50±0.57 | 5/5 |
| `cross_var` | 16.76±0.44 | 15.11±0.40 | +1.71±1.01 | 4/5 |

**4. 传统非 LLM 基线（第一轮切分与超参背景，38 维输入）**

| 模型 | nRMSE (%) 5 seed | MAE (MW) | R² |
|---|---:|---:|---:|
| `tab_lgbm`（LightGBM 400 树，lr 0.08，63 叶） | 12.45±0.12 | 1.568 | 0.821 |
| `tab_ridge`（numpy 正规方程，α=1） | 14.04 | 1.908 | 0.768 |
| `tab_climatology` | 20.57 | 2.962 | 0.543 |
| `tab_persistence` | 23.74 | 2.893 | 0.342 |

（注：当时审计环境 `sklearn` Ridge 拟合挂起，故用等价 numpy 正规方程；历史 `traditional_baselines` 目录中 `tab_lgbm` seed 20261222 单行值为 12.5219%，与后来 `trad_v2_per_station` 的 seed 20261222 值一致。）

**5. 嵌入几何修正、rich 提示与超参网格**

| 变体 | nRMSE (%) | 相对 cache_orig 差 (pp) | 显著 seed 数 |
|---|---:|---:|---:|
| `cache_center_l2` | **12.39±0.20** | −1.00±0.78 | 4/5 |
| `cache_center` | 12.47±0.18 | −0.92±0.86 | 4/5 |
| `cache_l2` | 12.50±0.26 | −0.89±0.80 | 4/5 |
| `hpo_lr1e4_drop0.1` | 13.09±0.44 | −0.30±1.13 | 4/5 |
| `cache_orig` | 13.39±0.77 | — | — |
| `rich_none`（逐日提示未归一化） | 13.53±0.66 | +0.14±0.30 | 1/5 |
| `rich_whiten` | 13.63±0.25 | +0.25±0.96 | 4/5 |
| `cache_whiten` | 13.95±0.27 | +0.57±0.61 | 2/5 |
| `hpo_lr1e4_drop0.1_whiten` | 14.92±0.22 | +1.54±0.88 | 5/5 |

- rich 逐日提示配置（当时单独存于 `config_rich.yaml`）：max tokens 512，2,034 条全唯一、数字掩码后 594 种、平均 414 token；嵌入余弦仍达 0.9938、有效秩 8.09，未解决几何坍缩。
- 验证集 HPO（42 窗、3 seed 平均，nRMSE%）：lr 1e-4/dropout 0.1 最优 11.91±0.54；lr 3e-4/dropout 0.1 为 12.43±1.02；lr 5e-4/dropout 0.1（原配置）为 12.58±0.83；lr 1e-3/dropout 0.1 为 13.46±0.14；dropout=0 时 lr 1e-4/3e-4/5e-4/1e-3 分别为 13.31±0.18 / 13.29±0.34 / 13.50±0.16 / 13.51±0.11。

**6. 切分与窗口步长敏感性（同一缓存与超参，5 seed）**

| 变体 | nRMSE (%) | 相对 per_station 差 (pp) | 显著 seed 数 |
|---|---:|---:|---:|
| `per_station`（stride=1） | 14.60±0.67 | — | — |
| `stride3` | 14.72±0.33 | +0.12±0.91 | 4/5 |
| `stride7` | 15.05±0.20 | +0.45±0.75 | 3/5 |
| `global_calendar` | 15.25±0.40 | +0.65±0.63 | 3/5 |

说明：此处 `per_station` 绝对值 14.60 高于旧 `route_cache` 13.42，源于重提取共享缓存存在 BF16 批次数值差（共享向量平均绝对差 3.4e-4、最大 0.25），在未归一化高学习率下足以改变训练轨迹；`global_calendar` 下 `station05` 训练日为 0、`station03` 仅 47 天，因此 +0.65 pp 同时混入了训练样本减少与零样本外推效应。

**7. 当时提出的改进方向及后续落实对照**
- 已落实进 v2 协议：统一超参 HPO（lr=1e-4、dropout=0.1、wd=0、d_model=128）；`cache_norm=center_l2` 且均值仅用训练集拟合；补齐深度基线站点特征；meta 记录超参并加入配置/数据指纹；随机 bank 随运行 seed 变化；开启确定性内核设置。
- 至今保留为可选扩展（未作为结论前提）：5 seed 平均预测 + 日块 bootstrap 主推断、`global_calendar` 主协议并列、stride 7、现代 TSFM 基线、LGBM 残差混合。

### 1.4 作废的 `unified_center_l2` 单 seed 重跑（2026-12-30 夜间，原 `results_cn` §9）

作废原因（2026-12-31 标注）：该轮为旧代码产物，存在 (a) `ArtifactReuse` 无配置指纹、`(b)` 随机 bank 固定 `cfg seed` 不随运行 seed 变化、`(c)` 早期 `center_l2` 均值曾用全库提示拟合（目录内残留旧产物）、`(d)` 非确定性 GPU 内核 等缺陷，**严禁与 v2 结果混排**。

- 当时 HPO：仅验证集 42 窗、seed 20261222，24 组网格（lr∈{1e-4,3e-4,5e-4} × dropout∈{0,0.1} × wd∈{0,1e-4} × d_model∈{64,128}），最优 `lr=1e-4, dropout=0.1, wd=0, d_model=128`，val nRMSE 10.880（次优 10.883），耗时 9m13s。当轮前置修复了 `center_l2` 均值仅用训练集拟合。
- 结果（单 seed nRMSE%，29,090 点；旧代码口径）：
  - exp1：`ours_nwp` 12.248、`ours_hist` 12.631、`patchtst` 13.751、`time_llm` 13.898、`cross_var` 14.968；
  - exp2：`ours_full` 12.246、`ablation_static_prompt` 12.243、`ablation_concat_fusion` 12.247、`ablation_shuffled_prompt` 12.333、`ablation_no_site` 12.650、`ablation_no_llm` 14.379；
  - exp3：`random_features_a` 12.232、`route_hf_lora` 12.242、`route_cache` 12.248、`random_backbone_c` 12.628、`random_backbone_b` 12.744、`route_hf_frozen` 12.760。
- 当时观察：cache 系变体聚集在 12.23–12.25%，随机特征与静态提示与完整模型同级；HF 对照在统一 lr=1e-4 下比各自原学习率变差。

### 1.5 v2 代码修复与复现核查备查（原审计 §8）

- **v2 引入的缺陷修复**：`ArtifactReuse` 增加 `config_fingerprint`（去 seed 配置哈希）与 `data_fingerprint`（测试键/目标/容量与划分样本数），无指纹或指纹不符的旧产物拒绝复用；`external_runs` 配 `include_history_power=True` 由静默补零改为直接报错；随机 bank 改用 `run_seed`；`set_seed` 开启 `cudnn.deterministic=True` 等确定性设置。
- **复现性残余说明**：开启确定性设置后同 seed 两次运行逐点一致；若未完全对齐 RNG（如 CUDA dropout 重复调用态），单次比对曾见 `ours_nwp` 最大逐点差约 0.13 MW（nRMSE 12.2478 vs 12.2452，差约 0.003 pp），远小于主对比效应（1.5–2.7 pp）。

---

## 二、PVOD 日前子项目：撤回诊断、旧框与已废止过程记录

### 2.1 0 h embargo 泄漏诊断撤回产物（原 `reports/main/` 与 `reports/sensitivity/`）

- 原 `reports/main/summary.json` 参数：`tag="main"`、`protocol_role="withdrawn_diagnostic"`、`status="withdrawn_leakage_diagnostic"`、`do_not_cite_as_result=true`；`embargo_hours=0.0`、`n_rows=104500`、`n_folds=87`、`n_target_days=317`、训练天数 30–334。
- 撤回原因：训练 cutoff 为 0 h embargo（包含了发布时点之后的标签信息），且完整表混入了已撤回的 `t-24h` 持久性模型；虽然折数也是 87，但与合法主协议 `business_day_ahead`（16 h embargo、105,083 行）完全不同，**永久禁止引用**。
- 处理：`reports/main/`（`summary.json`、`nrmse_overall.png`、`DEPRECATED.md`）与 `reports/sensitivity/DEPRECATED.md` 已从 Git 索引移出（本地保留）；仅用于生成该撤回产物的脚本 `pvod_sensitivity.py` 已从仓库删除。当前合法主结果为 `business_day_ahead`，合法 72 h 敏感性为 `embargo3_n105083`（83 折、98,846 行、286 目标日，同子集 `lgbm_full` 12.59% 对 12.48%）。

### 2.2 早期试运行（`reports/pilot/`）与旧框 `reports/embargo3/`

- `reports/pilot/summary.json`：`protocol_role="pilot_smoke_only"`、`do_not_cite_as_result=true`，`embargo_hours=0`，`n_rows=4407`、单站 4 折、121 个目标日（其中 `lgbm_phys` nRMSE 7.659% 仅为单站 4 折连通性试运行值，从未作为结果引用）。已从 Git 索引移出，本地保留。
- `reports/embargo3/`（旧 104,500 行派生框的 72 h 敏感性）：`n_rows=98263`、`n_folds=83`、`n_target_days=286`、训练天数 32–331，`lgbm_full` 点估计 nRMSE 12.4503%。该旧框样本规则额外要求 `t-24h` 非缺失（仅为历史对齐，不作模型输入），已被同口径去 `persist` 过滤的 `embargo3_n105083`（98,846 行）取代，**不与新主表混排**。其 `summary.json` 与旧图已从 Git 索引移出，本地保留。

### 2.3 撤回模型与事后探索记录

- **已撤回模型（不再训练或报告）**：`persistence`、`linear_sw_persist`、`linear_sw_cosz_persist`、`lgbm_persist`、`lgbm_resid`（均依赖业务时点不可获得的 `t-24h` 功率；`t-48h` 虽业务合法但仅作探索）。
- **旧框/事后探索数值（不进入当前主表）**：DLinear 外生适配旧框 n=104,467 时 nRMSE 16.74%（方法对照适配版）；探索性 `lgbm_full_p48` 为 12.876%（当时差 −0.058 pp）；训练天数 gate 在阈值 60（事后试 4 个阈值）时为 12.796%（事后探索，不冒充确认改进）。
- **PatchTST 早期官方仓库 1 epoch 试运行（2026-12-22，已废止记录）**：原 `method_controls/patchtst/` 仅有 `README.md` 与 `smoke_summary.json`（已从 Git 删除）。记录要点：上游 `ZjuMachine/PV-power` commit `bfd6bd5080ee33f2fff0395fd0c394c9ab8fcb2a`（Apache-2.0），仅对 S-1（station00）跑 1 个 epoch 耗时 20.1 min，**未产生完整可信结果**，`status` 为 `blocked_cpu_smoke`。**重要数据坑备查**：2026 Nature Communications 论文 Table 1 的 S-2 坐标对应 `station04`，而官方仓库 `S-2.csv` 文件名标签对应 `station01`（文件名标签错位），仅 S-1=station00 两边一致。

### 2.4 历史文献检索与下载记录（原 `download_list_2026-12-22.md` 与筛选历史段）

**OpenAlex 检索快照（2026-12-22）**：PVOD 原文 DOI `10.1016/j.solener.2021.09.050`，OpenAlex ID `W3205172610`，当时 `cited_by_count=138`。施引列表前排：Tao 2024 (Applied Energy, 126)、混合储能 (67)、BP-AdaBoost (66)、Inception-ResNet+Informer (59)、综述 (58)、fine-grained attention (55)、CDG (32)、MSTFCN (22)——“引用 PVOD”不等于“用 PVOD 做实验”。当时匿名 API 预算耗尽，新增条目暂不填引用数，避免混源编造。

**2026-12-22 候选下载清单（历史快照）**

| 优先级 | 论文（venue） | 当时引用数 | DOI / 链接 | 建议文件名 |
|---|---|---:|---|---|
| 1 | Tao et al., Operational day-ahead PV power forecasting based on transformer variant, Applied Energy 373 (2024) | 126 | https://doi.org/10.1016/j.apenergy.2024.123825 | `tao2024_transformer_variant.pdf` |
| 2 | Yang et al., Fine-Grained Temporal Attention and Cloud-Coverage Spatial Attention, IEEE TSTE 15 (2024) | 55 | https://doi.org/10.1109/TSTE.2023.3326887 | `yang2024_fine_grained_attention.pdf` |
| 3 | Liu et al., Corrected NWP and domain generalization, Energy and Buildings (2025) | 32 | https://doi.org/10.1016/j.enbuild.2024.115212 | `liu2025_cdg_nwp.pdf` |
| 4 | Ouyang et al., Multi-source temporal-feature convolutional networks (MSTFCN), Energy Informatics 8:68 (2025, OA) | 22 | https://doi.org/10.1186/s42162-025-00531-7 | `ouyang2025_mstfcn.pdf` |

- 可选经典文献：DLinear（DOI `10.1609/aaai.v37i9.26317`）、iTransformer（`10.48550/arXiv.2310.06625`）、TFT（`10.1016/j.ijforecast.2021.03.012`）、IEEE Access 2024 综述（`10.1109/ACCESS.2024.3496120`）。
- 当时废止的 `first_wave` 决策：按通用模型引用数先排 PatchTST (7445)、TimesNet (4577)、TimeMixer (1992)。后经方向调整将通用模型归入 `method_control_hold`（通用方法对照），把已读全文且使用 PVOD 的领域方法（MSTFCN、PTFNet、CDG）标为 `field_baseline_candidate`，Yang 2024（STLAN）因写“15 站选 6 邻站”与 PVOD v5 仅 10 站不符标为 `hold_data_conflict`。最新决策以 `projects/pv_pvod_day_ahead/method_controls/method_register.csv` 与 `report_cn.md` 为准。

### 2.5 从 Git 取消跟踪的历史汇总目录清单

以下汇总产物已从 Git 索引移除（本地磁盘保留、由 `.gitignore` 忽略）：
- LLM 第一轮运行汇总：`reports/runs/final_s20261222_exp{1..4}/`、`formal_s{261230,27,823,9102}/`、`all_seeds_*.csv`、`seed_consistency_audit.csv`。
- 作废单 seed 汇总：`reports/runs/unified_center_l2_s20261222/`、`reports/extensions/unified_center_l2_{1seed,hpo}/` 及 `runs/DEPRECATED_v2_20261231.json`。
- 2026-12-30 旧审计扩展汇总：`reports/extensions/{cache_norm_prompt,exp1_fair_site,smoke_ext,split_sensitivity,traditional_baselines}/` 以及旧审计脚本与报告（`reports/audit/AUDIT_cn.md`、`audit_*.py`、`stage1_check.*`、`hpo_val.py`、`hpo_center_l2.py`、`ext_run.py`、`run_extensions.py`、`summarize_ext.py`、`tab_baselines.py`、`hpo_stage1_lr_dropout.json`、`recomputed_vs_table.csv`）。上述关键指标已全部摘录在本文件 §一 中。
- 第一轮 LR range 试运行记录 `reports/smoke/R1_lr_range_2b/`。
- PVOD 撤回与旧框汇总：`reports/main/`、`reports/sensitivity/`、`reports/pilot/`、`reports/embargo3/`。
