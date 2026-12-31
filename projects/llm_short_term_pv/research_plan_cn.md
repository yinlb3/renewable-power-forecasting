# 基于 LLM 情景条件的短期光伏功率预测：实验计划（唯一执行蓝本）

> 本文件是本项目**唯一的实验计划文档**（2026-12-30 重写，仅保留本机有效配置与流程）。
> 结果、评分、结论与创新性排序见 [results_cn.md](results_cn.md)；代码使用见 [README.md](README.md)。
> 历史版本保留在 Git 历史中，不再维护。

## 1. 研究定位与问题

- 任务：基于公共数据 PVOD v5 的发电侧短期/日前光伏功率预测（7 天 168 h 多步、10 站联合建模）。
- 范式：**LLM + NWP 情景条件预测**。数值分支编码 7 天 NWP 与站点/时间/几何特征；LLM 支路将中文气象情景提示编码为条件向量，通过零初始化门控 FiLM 注入数值分支；同时比较三种 LLM 使用路线：
  - 路线 A（`cache`）：离线提取提示嵌入（2048 维）后训练小型下游网络；
  - 路线 B（`hf_frozen`）：冻结 Qwen3.5-2B BF16 主干，训练软提示、投影与下游网络；
  - 路线 C（`hf_lora`）：在 B 基础上对注意力投影层注入原生 PyTorch LoRA。
- 研究问题：
  1. LLM 条件支路相对深度基线（PatchTST、CrossVar、Time-LLM 变体）是否带来稳定增益？
  2. 增益来自哪里：LLM 支路、提示语义、站点特征、融合方式各贡献多少？
  3. 路线 A/B/C 的精度—效率权衡如何？预训练权重与提示嵌入相对随机对照是否必要？
  4. 在不同 lead_day 与 NWP 晴空指数条件下结果是否稳健？

## 2. 本机运行环境与配置

- 机器：NVIDIA GeForce RTX 4080 SUPER 16GB（16,376 MiB，驱动 621.47，CUDA UMD 13.5），Intel Core i7-14700KF（20 核/28 线程），32GB RAM（31.8 GiB 可见），Windows；`ml` conda 环境（Python 3.13.18，torch 2.15.0+cu134 / CUDA 13.4，transformers 5.27.1，bitsandbytes 0.51.0，accelerate 1.16.0，flash-linear-attention 0.6.2，triton-windows 3.9.0，numpy 2.5.5，pandas 3.1.2，pyarrow 26.0.1）。
- 模型：`D:/models/Qwen3.5-2B`，BF16；文本主干 1.882B 参数（3.51 GiB），整模含视觉塔 2.213B（视觉塔不参与训练）。
- 本地配置：`config.local.yaml`（gitignored）仅覆盖本机路径、seed 与学习率；冻结 `config.yaml` 不改：
  - `model.model_name_or_path: D:/models/Qwen3.5-2B`
  - `model.cache_npz_path: projects/llm_short_term_pv/reports/cache/qwen35_2b_prompt_cache.npz`
  - `extract.backend: hf_local`，`extract.hf_model_path: D:/models/Qwen3.5-2B`
  - `training.learning_rate: 0.0005`（仅由本地覆盖文件生效；冻结 `config.yaml` 为 0.0003。LoRA 变体**不再**由运行器覆写 2e-4，所有路线统一用同一学习率）
- 数据：PVOD v5（10 站，15 min，2018-07 至 2019-06），按站时间顺序 70/10/20 切分 + `embargo_steps=96`；训练 1,908 个 7 天窗口（239 步/epoch，batch=8），验证 42 个窗口（264 站点-日），测试 84 个窗口（560 站点-日，29,090 个白天点）。
- 输入：672 步 7 个 NWP 变量（`nwp_globalirrad/directirrad/temperature/humidity/windspeed/winddirection/pressure`）+ 站点/时间/几何特征（`x_dim=18`，`site_dim=8`）；`ours_hist` 另加截点前 4 天历史功率。
- 提示词：场站背景（经纬度、装机、倾角、容配比）+ 未来 7 天 NWP 统计（平均晴空指数、辐照波动系数、平均爬坡系数）+ 天气情景短语 + 任务指令；`max_text_tokens=128`。实测提示 token 最大 129，各路线统一截断 1 token（已知限制，见结果文档）。

## 3. 冻结超参与口径

| 项目 | 冻结值 |
|---|---|
| Seed | `[20261222, 261230, 27, 823, 9102]`，全部完成 |
| 模型结构 | `d_model=64`、4 头、2 层、dropout=0.1、patch 24/24、soft prompt 8、`gate_init=0`、FiLM 融合 |
| 温度尺度 | `cov_scales` 第 3 项 = 40.0（电池温度同尺度） |
| 情景阈值 | `rad_low=0.1937`、`rad_high=0.2527`、`var_high=1.5592`、`ramp_high=0.0897`（训练段 1,908 窗口分位数） |
| 实验 4 分层 | `cs_strata_edges=[0.0, 0.2858, 0.5744, 0.6856, 1.5]`（训练段白天 81,281 点 `kt` 分位数） |
| 优化器 | AdamW，常量调度 + 3% 线性 warmup，`weight_decay=0.0`，梯度裁剪 1.0 |
| 学习率 | 全部路线统一 5e-4（LR range test：cache ema 最小 lr≈1.97e-3，frozen≈9.1e-3，取保守值 5e-4）。历史上文档曾写“LoRA 2e-4（QLoRA 配方）”，但 `src/`/`run_exp.py` 无该覆写实现，旧 exp3 LoRA 实际同样用 5e-4；2026-12-31 起统一说明为 5e-4，不再单列 LoRA 学习率 |
| LoRA | r=8、α=8、dropout=0、目标层 `q_proj/k_proj/v_proj/in_proj_qkv` |
| 训练 | batch=8，eval_batch=32，epochs=30，patience=6，BF16（`amp=false`），gradient checkpointing 开启 |
| 站点特征 | 仅 PVOD 元数据派生字段（`use_profile`/`profile_quantile` 已删除） |
| 指标 | 主指标 `nrmse_cap_pct = 100*sqrt(mean(((y-yhat)/cap_mw)^2))`（白天点）；辅以 RMSE_MW、MAE_MW、nMAE_cap、R²；bootstrap 2,000 次按日块重采样（seed 20261222）给 95% CI 与配对差；**不输出 DM**（`dm_enabled=false`） |

## 4. 实验分组（全部 5 个 seed 均完整执行）

| 实验 | 变体（数量） | 说明 |
|---|---|---|
| 实验 1 深度基线对比 | `patchtst`、`cross_var`、`time_llm`、`ours_nwp`、`ours_hist`（5） | `ours_nwp` 为 NWP-only 完整模型（主模型）；`ours_hist` 带截点前历史功率，单列不与纯 NWP 基线混排 |
| 实验 2 消融与 LLM 贡献 | `ours_full`、`static_prompt`、`no_site`、`no_llm`、`concat_fusion`、`shuffled_prompt`（6） | 逐项去掉/替换一个因素；`no_site` 同时关闭数值站点特征与提示站点背景；`no_llm` 参数量匹配（2B 缓存维度 2048 下 276,279 vs 276,289，差 10 参数）；无 `no_profile` |
| 实验 3 方案 A/B/C 精度—效率 | `route_cache`、`route_hf_frozen`、`route_hf_lora`、`random_features_a`、`random_backbone_b`、`random_backbone_c`（6） | A 为离线缓存；B 为冻结主干+软提示；C 为 LoRA；随机特征/随机初始化主干作对照 |
| 实验 4 NWP 条件分层 | 零训练，复用实验 1 预测 | 按 `lead_day` 与 `cs_stratum` 分组统计 |

## 5. 执行、续存与验收流程

1. **静态与预检**：`py_compile`、`run_demo.py --lint-only`、`run_exp.py --check-plan`、`run_demo.py` 10/10、`scripts/repo_check.py`；数据核对（窗口数/样本数/提示哈希无缺失/提示 token 长度）；LR range test 写入 `reports/smoke/R1_lr_range_2b/`。
2. **路线 A 特征**：`extract_feat.py --from-pvod` 用本地 2B 提取 1,454 条唯一提示 → `reports/cache/qwen35_2b_prompt_cache.npz`（dim=2048）；提取中断落 `.partial<时间戳>.npz`，`--resume-from` 可续。
3. **训练与产物**：每 seed 依次执行 exp1–exp4；每个变体完成即由 `ArtifactReuse` 落盘 `preds.parquet` + `meta.json`（`tag+label+seed` 精确匹配），中断后可用新 run 目录复用已完成变体；最终目录保留完整 preds/meta/metrics/CI/contrasts/timing/summary。
4. **无人值守 Goal**：77 步（P0–P9，权重合计 456 min）+ P10 额外 4 seed；状态与活动日志在 `.workbuddy/goal/state.json`、`goalctl.py`、看板 `http://127.0.0.1:8770/`；每步状态必须对应磁盘真实结果。
5. **迭代复核**：证据复核→问题分类→修改策略→改代码/配置并过静态测试与 demo→只重新运行受影响变体→再分析→收敛判定；最多 20 轮。本轮实际执行 R1（修复 estimator/contrasts/demo 三个问题）与 R2（补齐 4 个额外 seed 并汇总），已收敛（2/20）。
6. **验收清单**：5 个 seed 的 exp1–exp4 预测/元数据/计时/指标/汇总齐全；主指标可由预测表独立复算；bootstrap/配对差可追溯；无 DM 输出；检查脚本全部通过；结论允许负结果并写明限制；未决项如实记录。

## 6. 实际执行记录与时间线（本机）

| 阶段 | 实际耗时/结果 |
|---|---|
| 预检 + LR range test | 数分钟；cache ema 最小 lr≈1.97e-3，frozen≈9.1e-3 → 全部路线统一 5e-4（无 LoRA 2e-4 覆写） |
| 路线 A 提特征（1,454 条） | 51.4 s（含加载；32 s 提取） |
| seed 20261222 exp1/exp2/exp3/exp4 | 1m41s / 2m43s / 29m33s / 秒级；HF 变体峰值显存约 11.3 GB |
| 其余 4 个 seed（261230/27/823/9102） | 串行总耗时 2 h 51 min（每 seed 约 35–46 min，含 exp1–exp4） |
| 复核与文档整理 | R1/R2 复核、指标再生、5 seed 汇总与评分（见 `results_cn.md`） |

> 结果、有效性审计、评分、结论与科研创新性排序统一见 [results_cn.md](results_cn.md)；原始数据在 `reports/` 下，不再另设结果/复核文档。



## 7. 2026-12-30 审计后的后续实验计划（未改变 §3 冻结口径，作为下一轮）

> 审计证据与新增结果见 `reports/audit/AUDIT_cn.md` 与 `results_cn.md` §8。

1. **统一超参**：先在 `cache_norm=center_l2` 几何下对 main model 做验证集 HPO（lr、dropout、d_model、wd、patch、batch；多 seed 重复），选定唯一一份超参后 exp1–exp4 全部变体（含 HF frozen/LoRA 与随机主干）5 seed 统一重跑；禁止逐模型单独调参。预计全量 ≥3–4 h，需在空载 GPU 上串行执行。
2. **基线扩容**：主表加入传统非 LLM 基线（LightGBM/Ridge/气候态/持续性，已实现于 `reports/audit/tab_baselines.py`）与公平深度基线（PatchTST/CrossVar/Time-LLM 均带站点特征）；可选补 Chronos-2/CoRA/UniCA/LightGTS-Cov/PARA-PV/VOLT 等现代 TSFM（本地文献篇关摘筛查见 `literature/catalog` 与 `reading_notes/skim-tsfm-2026.md`）。
3. **数据与泄露**：主协议改用 `split.mode=global_calendar` 或双协议并列（消除 station05 跨站日历重叠）；训练窗口 stride 改 7 去重叠或按覆盖次数加权；核查 PVOD `nwp_*` 发布时点属性。
4. **提示词升级**：修复昼间统计、取消 128 token 截断（或压缩模板至 ≤128）、使用 rich 逐日提示模板；离线缓存向量默认 `cache_norm=center_l2`；提示多样性以模板数、distinct-n、嵌入余弦/有效秩/线性探针共同度量。
5. **统计口径**：以 5 seed 平均预测 + 日块 bootstrap 为主推断；report 配对差 CI 与效应量，不止报“显著 seed 数”；多消融做 Holm/BH 校正。
6. **路线选择**：在统一超参下重新比较 cache（center_l2）/frozen/LoRA/随机对照的精度-显存-时延 Pareto；评估 LLM 条件仅作 LGBM 残差校正的混合方案。

> **2026-12-30 文献补充（2026-12-30 提交，`80330d2`）：** 本轮新增 14 篇 LLM 提示/嵌入各向异性/基线核查笔记（`literature/reading_notes/`，索引见 [literature/README.md](literature/README.md)）与 6 篇 PVOD 侧对应笔记；单份资产登记见 `literature/catalog/literature_assets_20261230.json`。其中与本计划 §7 对应的证据：Tan et al. 2024（预训练 vs 随机初始化 2×2、PAttn、多次运行 CI）、Su et al. 2021 / Timkey & van Schijndel 2021 / Ethayarajh 2019（嵌入各向异性与白化，注意只用训练集拟合 μ/W 的防泄漏点）、Williams et al. 2024（Context is Key）、Perez et al. 2018（FiLM 条件化）、Rahimi & Recht 2007（随机特征对照）以及 Liu et al. 2026 SolarTime-LLM 源码精读。文献为机制证据与方法参照，不改变 §3 冻结口径；实际实验在本轮之后按 §7 推进。

### 7.1 2026-12-31 进度更新（V2 统一协议）

- **已完成代码/验证**：ArtifactReuse 配置+数据指纹（a01）；external_runs 历史功率报错（a02）；random_features_a 用运行 seed（a03）；LoRA 2e-4 文档更正、全路线统一 5e-4 历史口径（a04）；确定性内核（a05）；global_calendar 支持与 gc 缓存合并 1527×2048（b01）；stride 可配（b02）；`stats_v2.py` 五 seed 平均预测+日块 bootstrap+Holm/BH（b03）；TSFM 接口（b04，仅代码）；传统基线统一口径脚本与提示多样性脚本（b05）；`stage2_check.py` 17/17 PASS（c01）；旧统一单 seed 结果作废标注（c04）。
- **本轮交付（单 seed 20261222，per_station）**：`reports/runs/v2_main_s20261222/` exp1–4 全量，`verify_v2_run` 17/17 通过；结果见 `results_cn.md` §10。
- **本轮未交付（保留计划，下轮）**：seed 2–5（P4）、global_calendar 双协议对照（P5）、stride7 敏感性、传统基线两协议 5 seed 重跑、提示词富化/昼间统计消融、LGBM 残差混合、路线 Pareto 重训（复用既有 timing）、TSFM 运行。
- **统一超参**：沿用既有选定 lr=1e-4、wd=0、dropout=0.1、d_model=128（val 复核 10.822，与旧 10.880 同级），全部变体一致，不逐模型调参。
### 7.2 LoRA 超参最终确定（2026-12-31）

- **主实验 LoRA 参数固定为 `L0_baseline`**：`lr=1e-4, wd=0, dropout=0, rank=8, alpha=8, target=[q_proj,k_proj,v_proj,in_proj_qkv], lr_schedule=const, grad_accum=1, batch=8, epochs=30, patience=6, warmup 3%`。全部 v2 主实验（exp1–4，seed 20261222）本来就用这套；其余变体无需重跑。
- 文献默认值尝试（L1 `+dropout0.05 +wd0.01 +o_proj` 12.251、L2 `+grad_accum2 +cosine +o_proj` 12.311、L3 `+cosine +o_proj` 12.363）全部差于 L0（12.098），L4 真 `batch16+lr2e-4` 因显存贴顶中止。记录见 `reports/extensions/lora_hparam_trials/` 与 `results_cn §10.4`。
- 结论：不做 LoRA 专属 HPO；保留 L0_baseline，按“与 L0 的差异”命名尝试组（`hn_*`）。
### 7.3 本地保存模型参数的目录约定

- 从 2026-12-31 起，之后需要落盘训练的模型参数统一保存到仓库根 `local_models/runs/`（Git 已忽略，属本地产物，不提交/上传）；文件夹名须带区分信息，建议 `<日期>_<项目>_<协议>_<模型或变体>_<seed>`，例如 `20261231_lora_combo_per_station_hf_lora_s20261222/`。
- 目前历史训练**未保存**任何训练权重（trainer 仅内存 best_state，不写盘）；如需事后提取快照，可在 Trainer 中加 checkpoint 导出钩子再导出到该目录。
- 预训练权重仍在 `D:/models/Qwen3.5-2B` 等，不随实验复制。
### 7.4 LoRA 主视角消融（§7.4）

- 2026-12-31 完成 seed 20261222 单 seed 的 LoRA 消融网格（`reports/runs/v2_lora_abl_s20261222/`，7 变体，含可选 hist）：`lora_full` 12.102 为基准，`static` +0.012／`hist` +0.018 不显著，`concat` +1.013、`shuffled` +1.276、`no_site` +1.309、`no_llm` +2.192 均显著变差。结果见 `results_cn §10.5`，含 Holm/BH 校正（`contrasts_adj.csv`）。
- 修复：`models.py` forward 的 FiLM 分支加 dtype 对齐（`ctx.to(film weight dtype)`，`fs/fb` 回 `h_num.dtype`），解决 `no_site` 变体下 `mat1 and mat2 must have the same dtype (BFloat16 vs Float)`；`lora_ablation.py` 增加 `--skip-existing` 断点复用、`hist.get('predict_peak_vram_gb', 0.0)` 容错。
