# 基于 LLM 情景条件的短期光伏功率预测：实验计划（唯一执行蓝本）

> 本文件是本项目**唯一的实验计划文档**（2026-12-30 重写，仅保留 PC3070 本机有效配置与流程）。
> 结果、评分、结论与创新性排序见 [results_cn.md](results_cn.md)；代码使用见 [README.md](README.md)。
> 历史版本保留在 Git 历史中，不再维护。

## 1. 研究定位与问题

- 任务：基于公共数据 PVOD v5 的发电侧短期/日前光伏功率预测（7 天 168 h 多步、10 站联合建模）。
- 范式：**LLM + NWP 情景条件预测**。数值分支编码 7 天 NWP 与站点/时间/几何特征；LLM 支路将中文气象情景提示编码为条件向量，通过零初始化门控 FiLM 注入数值分支；同时比较三种 LLM 使用路线：
  - 路线 A（`cache`）：离线提取提示嵌入（1024 维）后训练小型下游网络；
  - 路线 B（`hf_frozen`）：冻结 Qwen3.5-0.8B BF16 主干，训练软提示、投影与下游网络；
  - 路线 C（`hf_lora`）：在 B 基础上对注意力投影层注入原生 PyTorch LoRA。
- 研究问题：
  1. LLM 条件支路相对深度基线（PatchTST、CrossVar、Time-LLM 变体）是否带来稳定增益？
  2. 增益来自哪里：LLM 支路、提示语义、站点特征、融合方式各贡献多少？
  3. 路线 A/B/C 的精度—效率权衡如何？预训练权重与提示嵌入相对随机对照是否必要？
  4. 在不同 lead_day 与 NWP 晴空指数条件下结果是否稳健？

## 2. 本机运行环境与配置（PC3070）

- 机器：NVIDIA GeForce RTX 3070 Ti Laptop GPU 8GB（8,192 MiB，驱动 621.47，CUDA UMD 13.5），12th Gen Intel Core i7-12700H（20 个逻辑处理器），15.7 GiB 内存，Windows；`ml` conda 环境（Python 3.13.18，torch 2.15.0+cu134 / CUDA 13.4，transformers 5.27.1，bitsandbytes 0.51.0，accelerate 1.16.0，flash-linear-attention 0.6.2，triton-windows 3.9.0.post30，numpy 2.5.5，pandas 3.1.2，pyarrow 26.0.1，PyYAML 6.0.5，scipy 1.18.1）。
- 模型：`D:/models/Qwen3.5-0.8B`，BF16；权重文件约 1.75 GB；加载总参数 752,611,969（冻结路线）/754,037,377（LoRA 路线）；可训练参数：cache 类 210,753、frozen 218,945、LoRA 1,644,353、no_llm 210,747。
- 本地配置（`config.yaml` 即 PC3070 本机配置；`config.local.yaml` 可选覆盖本机路径/seed/学习率）：
  - `model.model_name_or_path: D:/models/Qwen3.5-0.8B`
  - `model.cache_npz_path: projects/llm_short_term_pv/reports/cache/qwen35_0p8b_prompts_1454.npz`
  - `extract.backend: hf_local`，`extract.hf_model_path: D:/models/Qwen3.5-0.8B`
  - `prompt.max_text_tokens: 160`（实测提示最大 129 token，不再截断）
  - `training.learning_rates: {cache: 0.001, hf_frozen: 0.002, hf_lora: 0.0002, none: 0.001}`；`training.learning_rate: 0.0003` 保留给 cache 类深度基线
- 数据：PVOD v5（10 站，15 min，2018-07 至 2019-06），按站时间顺序 70/10/20 切分 + `embargo_steps=96`（配置含义为切分点两侧各 96 步，实测相邻切分最小间隔 2 天）；训练 1,908 个 7 天窗口（239 步/epoch，batch=8），验证 42 个窗口（264 站点-日），测试 84 个窗口（560 站点-日，29,090 个白天点）。
- 输入：672 步 7 个 NWP 变量（`nwp_globalirrad/directirrad/temperature/humidity/windspeed/winddirection/pressure`）+ 站点/时间/几何特征（`x_dim=18`，`site_dim=8`）；`ours_hist` 另加截点前 4 天历史功率。
- 提示词：场站背景（经纬度、装机、倾角、容配比）+ 未来 7 天 NWP 统计（平均晴空指数、辐照波动系数、平均爬坡系数）+ 天气情景短语 + 任务指令；`max_text_tokens=160`。

## 3. 冻结超参与口径

| 项目 | 冻结值 |
|---|---|
| Seed | 配置队列 `[20261222, 261230, 27, 823, 9102]`；**本轮仅执行 `20261222`**，其余 4 个 seed 未运行 |
| 模型结构 | `d_model=64`、4 头、2 层、dropout=0.1、patch 24/24、soft prompt 8、`gate_init=0`、FiLM 融合 |
| 温度尺度 | `cov_scales` 第 3 项 = 40.0（电池温度同尺度） |
| 情景阈值 | `rad_low=0.1937`、`rad_high=0.2527`、`var_high=1.5592`、`ramp_high=0.0897`（训练段 1,908 窗口分位数） |
| 实验 4 分层 | `cs_strata_edges=[0.0, 0.2858, 0.5744, 0.6856, 1.5]`（训练段白天 81,281 点 `kt` 分位数） |
| 优化器 | AdamW，常量调度 + 3% 线性 warmup，`weight_decay=0.0`，梯度裁剪 1.0 |
| 学习率 | cache 类 1e-3（LR range test：平滑最小 lr≈1.76e-3，发散点 9.62e-3）；frozen 2e-3（最小 lr≈3.88e-3，发散点 8.40e-3）；LoRA 2e-4（QLoRA 配方，1 epoch 短确认）；none 1e-3 |
| LoRA | r=8、α=8、dropout=0、目标层 `q_proj/k_proj/v_proj/in_proj_qkv` |
| 训练 | batch=8，eval_batch=32，epochs=30，patience=6，BF16（`amp=false`），gradient checkpointing 开启 |
| 站点特征 | 仅 PVOD 元数据派生字段（`use_profile`/`profile_quantile` 已删除） |
| 指标 | 主指标 `nrmse_cap_pct = 100*sqrt(mean(((y-yhat)/cap_mw)^2))`（白天点）；辅以 RMSE_MW、MAE_MW、nMAE_cap、R²；bootstrap 2,000 次按日块重采样（seed 20261222）给 95% CI 与配对差；**不输出 DM**（`dm_enabled=false`） |

## 4. 实验分组（seed 20261222 全部执行）

| 实验 | 变体（数量） | 说明 |
|---|---|---|
| 实验 1 深度基线对比 | `patchtst`、`cross_var`、`time_llm`、`ours_nwp`、`ours_hist`（5） | `ours_nwp` 为 NWP-only 完整模型（主模型）；`ours_hist` 带截点前历史功率，单列不与纯 NWP 基线混排 |
| 实验 2 消融与 LLM 贡献 | `ours_full`、`static_prompt`、`no_site`、`no_llm`、`concat_fusion`、`shuffled_prompt`（6） | 逐项去掉/替换一个因素；`no_site` 同时关闭数值站点特征与提示站点背景；`no_llm` 参数量匹配（0.8B 缓存维度 1024 下 210,747 vs 210,753，差 6 参数）；无 `no_profile` |
| 实验 3 方案 A/B/C 精度—效率 | `route_cache`、`route_hf_frozen`、`route_hf_lora`、`random_features_a`、`random_backbone_b`、`random_backbone_c`（6） | A 为离线缓存；B 为冻结主干+软提示；C 为 LoRA；随机特征/随机初始化主干作对照 |
| 实验 4 NWP 条件分层 | 零训练，复用实验 1 预测 | 按 `lead_day` 与 `cs_stratum` 分组统计，并输出分层配对 bootstrap CI/contrasts |

## 5. 执行、续存与验收流程

1. **静态与预检**：`py_compile`、`run_demo.py --lint-only`、`run_exp.py --check-plan`、`run_demo.py` 10/10、`scripts/repo_check.py`；数据核对（10 站、1908/42/84 窗口、29,090 白天点、提示哈希 1454 全覆盖、提示 token 长度、scaler 仅训练段、历史功率截点哨兵）；LR range test 记录在 `reports/smoke/R1_lr_range_0p8b/`。
2. **路线 A 特征**：`extract_feat.py --from-pvod` 用本地 0.8B 提取 1,454 条唯一提示 → `reports/cache/qwen35_0p8b_prompts_1454.npz`（dim=1024；sha256=`f1b0b37c163aab83cfe7038d827f20b0e05b6dab8dc7b1d7e6211ab95aea6880`）；提取中断落 `.partial<时间戳>.npz`，`--resume-from` 可续。
3. **训练与产物**：seed 20261222 依次执行 exp1–exp4；每个变体完成即由 `ArtifactReuse` 落盘 `preds.parquet` + `meta.json`（`tag+label+seed` 精确匹配），中断后可用新 run 目录复用已完成变体；最终目录保留完整 preds/meta/metrics/CI/contrasts/timing/summary。
4. **无人值守 Goal**：原 77 步（P0–P9，权重合计 456 min）+ R2 追加 4 步，实际完成 81/81 步；状态与活动日志在 `.workbuddy/goal/state.json`、`goalctl.py`、看板 `http://127.0.0.1:8770/`；每步状态必须对应磁盘真实结果。
5. **迭代复核**：证据复核→问题分类→修改策略→改代码/配置并过静态测试与 demo→只重新计算受影响指标→再分析→收敛判定；最多 20 轮。本轮实际执行 R1（修复 estimator `per_arm`、contrasts 基址、exp4/exp1 分层 CI、`run_exp.py --seeds`、runner `e1_labels` 作用域、demo cache 隔离六个问题）与 R2（无修改干净复核），已收敛（2/20）。
6. **验收清单**：seed 20261222 的 exp1–exp4 预测/元数据/计时/指标/汇总齐全；主指标可由预测表独立复算（17 模型 max_abs_diff=0.0）；bootstrap/配对差可追溯；无 DM 输出；检查脚本全部通过；结论允许负结果并写明限制；未运行的其余 seed 如实记录。

## 6. 实际执行记录与时间线（PC3070）

| 阶段 | 实际耗时/结果 |
|---|---|
| 预检 + LR range test | 约 15 min（含 0.8B 加载/首次 Triton 编译）；cache 478 步 14.7s，平滑最小 lr≈1.76e-3→取 1e-3；frozen 478 步 525.8s（含编译），峰值显存 4.12GB，最小 lr≈3.88e-3→取 2e-3；LoRA 1 epoch 140.1s，val 0.02059，峰值 4.00GB，lr=2e-4 |
| 路线 A 提特征（1,454 条） | 提取循环 59.1 s（端到端约 70 s，含加载/首次编译），dim=1024，6,329,108 字节；缓存校验 0 缺失/0 冗余 |
| seed 20261222 exp1 | 5 变体训练合计约 506 s（8.4 min）；`ours_nwp` 13.615% 最佳 |
| seed 20261222 exp2 | 6 变体训练合计约 569 s（9.5 min）；`concat_fusion` 12.426% 最佳 |
| seed 20261222 exp3 | 墙钟约 1 h 54 min（6 变体，早停后训练合计约 1.87 h）；HF 变体峰值显存 5.46–5.55 GB；`random_backbone_b` 12.401% 最佳 |
| seed 20261222 exp4 | 秒级（零训练，复用 exp1 预测；35 行 lead_day + 20 行 kt 分层，含分层 CI/contrasts） |
| 其余 4 个 seed（261230/27/823/9102） | **未运行**；按本次早停实测预计约 2.2–2.6 h/seed（跑满 30 epoch 上限约 5.5 h/seed），复用同一 1,454×1024 缓存 |
| 复核与文档整理 | R1 统计修复与零重训复用重算（exp1/2/4 在 r1b、exp3 在 exp3_r1）+ R2 无修改干净复核；随后按 PC3070 格式合并为唯一计划/结果文档并清理旧文档 |

> 结果、有效性审计、评分、结论与科研创新性排序统一见 [results_cn.md](results_cn.md)；原始数据在 `reports/` 下，不再另设结果/复核文档。
