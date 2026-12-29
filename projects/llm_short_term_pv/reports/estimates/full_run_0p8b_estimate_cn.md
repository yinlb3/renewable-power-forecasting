# 本机 0.8B 档完整实验耗时估算（单 seed，基于实测，2026-12-30）

- 机器：RTX 3070 Ti Laptop 8GB；`ml` 环境；`training.seeds` 已设为单 seed 20261222。
- 数据口径：PVOD v5 真实切分；训练 1,908 个 7 天窗口，batch=8 → **239 步/epoch**；
  验证 264 个站点-日（约 42 个窗口），测试 560 个站点-日（约 84 个窗口）。
- 正式配置：batch 8，epochs 30，patience 6；默认单 seed（多 seed 时按数量线性乘）。

## 1. 实测步时与基础耗时

| 组件 | 实测值 | 条件 |
|---|---|---|
| 路线 A 提特征 | 约 0.35 条/s（1,454 个唯一提示约 69 min） | 0.8B `hf_local` 真实权重 |
| 缓存/数值臂训练步时（PatchTST） | 0.0155 s/步；30 epoch ≈ 1.85 min | B=8，真实 PVOD batch |
| 缓存/数值臂训练步时（CrossVar） | 0.0160 s/步；30 epoch ≈ 1.91 min | 同上 |
| 缓存/数值臂训练步时（Time-LLM 变体） | 0.0133 s/步；30 epoch ≈ 1.59 min | 同上 |
| 缓存/数值臂训练步时（ours/A 路线） | 0.0206 s/步；30 epoch ≈ 2.46 min | 同上 |
| 0.8B 主干 HF 臂训练步时（B/C） | 0.52 s/步；30 epoch ≈ 62.1 min = 1.04 h | R5 端到端实测（26 步 13.5 s） |
| 0.8B 模型加载 | 约 22 s/次 | R5；每个 HF 臂加载一次 |
| Triton 首次反向编译 | 约 7.4 min（一次性，已缓存） | R2 实测 441.8 s |

## 2. 按实验估算（单 seed，30 epoch 上限）

| 实验 | 变体数与类型 | 30 epoch 估计 |
|---|---|---|
| 路线 A 提特征（共享） | 1,454 个唯一提示，0.8B | **约 69 min** |
| 实验 1：深度基线对比 | 5 臂（PatchTST、CrossVar、Time-LLM 变体、ours_nwp、ours_hist） | **约 10 min** |
| 实验 2：消融与 LLM 贡献分析 | 6 个变体（完整模型、static_prompt、no_site、no_llm、concat_fusion、shuffled_prompt） | **约 15 min** |
| 实验 3：方案 A/B/C 精度—效率权衡 | 6 臂：cache 类 2 个（route_cache、random_features_a，约 5 min）+ HF 类 4 个（route_hf_frozen、route_hf_lora、random_backbone_b、random_backbone_c，4×62.1 min） | **约 4.23 h** |
| 实验 4：NWP 条件分层评估 | 零训练（复用已存预测） | 秒级 |
| 模型加载/一次性编译 | 4 个 HF 臂 ×22 s + 首次编译约 7 min（已缓存则省） | 约 9 min |
| **合计（30 epoch 上限）** | | **约 6.0 h** |

- 若早停使有效 epoch 降到约 10：训练部分约为 1/3，加上固定提特征 69 min，
  总计约 **3 小时**；实际预计 **3–6 小时**。
- 若启用 `experiments.artifacts.source_dirs` 复用实验间共享的完整模型预测
  （`ours_nwp` / `ours_full` / `route_cache` 为同一配置），还能省几分钟。
- 注意：以上是 0.8B 本机估算；4B 在本机 8 GB 上训练未跑通（NF4 batch=8 OOM），
  换 16 GB 及以上机器需按 4B 重新冒烟后更新估算。

## 3. 口径说明

1. 指标（点估计）均直接在全部测试样本上计算；bootstrap CI 仅用于置信区间估计，
   已默认保留（`metrics.n_boot: 2000`），计算耗时约 0.1 s，可设 0 关闭。
2. 估算为线性外推，未计磁盘 I/O 抖动与早停回合差异；正式耗时以实际运行
   `exp*_timing.csv` → `RunTimeEstimator` 汇总为准。
3. 可行性与计时只验证工程链路，1 epoch/单站精度不具统计意义。
