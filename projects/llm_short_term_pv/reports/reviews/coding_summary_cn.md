# llm_short_term_pv 编码与复核总结（R1–R4）

- 日期：2026-12-30
- 状态：编码收敛（R3、R4 连续两轮干净），具备正式启动条件；**未启动全量正式训练**。
- 目标档位：沿用 4B 代码配置，本机真实权重可行性验证使用 0.8B（`D:/models/Qwen3.5-0.8B`）；`model.model_name_or_path` 可切换。

## 1. 本轮交付

### 实验 1：深度基线对比（Deep-Baseline Comparison）
- `ours_nwp` / `ours_hist` 拆成独立条目，注册表与配置同步；`ours` 保留兼容别名。
- `include_history_power` 完整实现：取窗口起点业务截点前的同刻历史功率 `y/cap_mw` 与观测掩码，截点后数据严格不可见（哨兵语义）。
- 3 seed 逐 seed 指标 + 均值±标准差（`nrmse_cap_pct`、`rmse_mw`、`mae_mw`、`nmae_cap_pct`、R²）；bootstrap 95% CI、配对差 `diff_pp` / `rel_diff_pct`、DM p 值随表输出。

### 实验 2：消融与 LLM 贡献分析（Ablation and LLM-Contribution Analysis）
- `ABLATION_MAP` 补齐：`no_profile`、`shuffled_prompt`；`film_fusion` 因与完整模型默认 `inject_mode: film` 重复已移除；与 `static_prompt`、`no_site`、`no_llm`、`concat_fusion` 一起列入实验 2；`no_llm` 增加 `TransformerParamMatcher` 参数预算对齐（1024 维缓存差 6 个参数）。实验 3 方案对比组加入随机初始化提示特征 `random_features_a` 与 B/C 随机初始化主干网络对照（`experiments.exp3.random_controls`）。
- `random_init_backbone` 支持随机初始化主干网络对照（BF16、正常上设备、不走量化设备固定逻辑）。
- `no_llm` 额外 Transformer 使用 `model.no_llm_layers`；每臂输出可训练/总参数量对照。

### 实验 3：方案 A/B/C 精度—效率权衡（Route A/B/C Accuracy-Efficiency Trade-off）
- 训练/推理墙钟时间与峰值显存逐 run 输出（`exp*_timing.csv`）并生成 `exp3_summary.csv`（精度 + 墙钟 + 显存）。
- `src/artifacts.py`（`ArtifactReuse`）：按 `(exp, label, seed)` 查找、校验并复用已存预测产物（完整列 parquet + meta），不重复训练。
- `src/estimator.py`（`RunTimeEstimator`）：用可行性验证计时行按完整 `epochs × seeds` 线性外推，写 `reports/estimates/estimate_*.{json,md}`。

### 路线 A（HF 本地离线提特征）
- `extract_feat.py` 新增 `--backend hf_local` 与 `extract.*` 显式键（`hf_model_path`、`hf_device`、`hf_dtype`、`hf_pooling`），保留 llama.cpp HTTP 接口与旧键。
- 输出与下游兼容的 `.npz`（`hashes/vectors/meta`，meta 记录 backend/pooling/dim/fingerprint 信息），`--limit`、`--resume-from` 行为保留。

### 实验 4：NWP 条件分层评估（NWP-Condition Stratified Evaluation）
- 复用实验 1 已存预测，按晴空指数分层（`metrics.cs_strata_edges`）输出各层 `nrmse_cap_pct` 与配对 bootstrap CI；`--exp 1,4` 可用。

## 2. 多轮迭代与修复摘要

| 轮次 | 结论 | 关键问题/修复 |
|---|---|---|
| R1 | 首轮编码，38/44 步完成 | e03 产物复用、e04 耗时估算未完成；f05 真权重提取跳过 |
| R2 | 复核并修复 | ① `ours_hist` 未按臂切换数据包（`DataBundle.rebuild` + runner 按臂选择，x_dim 18→26）；② 复用产物缺列（改为全列保存）；③ 随机初始化主干网络与量化标记冲突（BF16 + 正常设备放置）；④ `no_llm_layers` 未生效；⑤ `hf_dtype` 未生效；补齐 e03/e04 并完成 f05 |
| R3 | 干净轮 1 | 静态 0 问题、demo 10/10、0.8B 提取通过 |
| R4 | 干净轮 2 → 收敛 | 同 R3，无新增问题 |

## 3. 复核证据（本机 ml 环境）

- `py_compile` 全量通过；`run_demo.py --lint-only` 0 issues；`run_exp.py --check-plan` 通过。
- `run_demo.py` 10/10 组通过；`run_exp.py --demo` 实验 1–4 全过。
- 复用实测：复用运行 0.28 s，指标逐值一致。
- 0.8B 真实权重：路线 A 提取 3 条提示 32.6 s（dim=1024）；路线 C LoRA 加载 21.5 s，首步 441.8 s（Triton 首次编译），稳态 **0.6 s/步**，峰值显存 **1.99 GB**，软提示/投影层梯度存在。
- 估算样例：`reports/estimates/estimate_R4_estimate_demo.md`（合成 demo 时序，仅演示格式）。

## 4. 结果与产物存放规范

所有运行产物在 `projects/llm_short_term_pv/reports/`（本地目录，Git 忽略）：
- `runs/<run_id>/`：各实验表（overall / bootstrap_ci / contrasts / dm / timing / summary）与逐 run 预测 parquet + meta；
- `smoke/<round_id>/`：可行性验证产物（如 `R2_routeA_0p8b/`、`R3_routeA_0p8b/`、`R4_routeA_0p8b/`）；
- `estimates/`：耗时外推结果（json + md）；
- `reviews/round_01.md` … `round_04.md`：逐轮复核记录；
- `cache/`：路线 A 特征缓存（预留）。

## 5. 遗留风险与未做事项

1. 本机 8GB 显存跑 4B：NF4 训练步在 bnb 反量化回退路径 OOM（batch=8 累计 13.9 GB）；batch=1 训练步此前超时未出结果，而 0.8B 首步耗时 441.8 s 提示很可能是首次反向编译，需在大显存环境或更长时间窗口复测。
2. 未下载 2B 权重；本机真权重可行性验证以 0.8B 完成，4B 仅完成文档与配置定义。
3. 路线 A 全量特征提取与实验 1–4 全量正式训练尚未启动，等审核后另行执行。
4. 估算器基于单次可行性验证计时线性外推，未计入早停与数据加载开销；正式耗时应以实跑为准。

## 6. 补充：方案 B/C 真实权重端到端可行性验证（R5，2026-12-30 补做）

- 目的：验证 B/C 在真实 0.8B 权重下经 `ExperimentRunner` 的工程链路（分词→主干网络→
  训练器→预测→指标/表输出→计时显存），**不评估模型精度**；1 站 / 1 epoch / 1 seed /
  9 个测试窗的 nRMSE、R² 等仅供管线可行性验证，不具统计意义，不作为结果引用。
- 配置：`data.max_stations=1`、`training.epochs=1`、`seeds=[20261222]`、
  `model.model_name_or_path=D:/models/Qwen3.5-0.8B`、`quant_bits=16`、
  `experiments.exp3.modes=['hf_frozen','hf_lora']`；产物在 `reports/smoke/R5_bc_0p8b/run/`。
- 工程验证结论：
  - 两条路线均完整跑通并写出 `exp3_timing.csv`、`exp3_summary.csv`、
    `exp3_metrics_overall.csv`、bootstrap/contrasts/dm、预测 parquet 与 `run.log`；
  - 可训练参数：B `route_hf_frozen` 218,945，C `route_hf_lora` 1,644,353；
  - 运行条件：单站 203 训练窗 / 26 步每 epoch / batch=8；峰值显存 3.40GB（B）、
    3.44GB（C）；C 路稳态 0.52 s/步（26 步 13.5s，不含首次编译）；B 路首轮 37.4s
    含冻结图首次编译；端到端总耗时 97.1s（含两次模型加载）。
- 对应完整训练的 3 seed / 30 epoch 估算见
  `reports/estimates/full_run_0p8b_estimate_cn.md` 与 `reports/estimates/estimate_run.md`。
