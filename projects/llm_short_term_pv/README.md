# LLM-Based Short-Term PV Power Forecasting

Qwen3.5 LLM+NWP 情景条件短期光伏功率预测子项目（PVOD v5，7 天 168 h 多步、10 站联合建模，路线 A/B/C 与随机对照）。仅使用深度模型基线，非深度模型不参与对比。

## 文档入口（每个主题只保留一份）

- **实验计划（唯一）**：[research_plan_cn.md](research_plan_cn.md) — 研究问题、冻结超参、数据口径、实验分组、执行/验收流程与时间线。
- **结果与结论（唯一）**：[results_cn.md](results_cn.md) — seed 20261222 有效性审计、单 seed 评分、实验结果、分析结论与科研创新性排序、工程/实现发现、局限、产物路径。
- **文献索引与阅读笔记**：[literature/阅读笔记索引与下载清单_cn.md](literature/阅读笔记索引与下载清单_cn.md)
- **配置**：[config.yaml](config.yaml) 为 PC3070 本机配置；`config.local.yaml`（gitignored）可覆盖本机路径/seed/学习率。

> **文档整理说明**：原分轮复核记录（`reports/reviews/*`）、预检与运行时估算（`reports/preflight/*`、`reports/estimates/*`）、分实验/复核报告、旧计划表（`experiment_plan_table_cn.md`）与审稿笔记（`review_notes_cn.md`）、旧 smoke 产物、LR 原始目录与首 seed 重复训练/重算目录，已移入本地 `.local_backup/llm_pc3070_consolidation_20261230/`（Git 忽略，可恢复；旧计划表/审稿笔记等 B 版本文件亦在 Git 历史中保留）。原因是这些文档包含被最终结果覆盖的过时结论或重复副本；现工作区只保留唯一的计划文档 `research_plan_cn.md` 与唯一的结果文档 `results_cn.md`，原始数据保留在 `reports/runs/`、`reports/cache/`、`reports/smoke/R1_lr_range_0p8b/`。

## 本机硬件与软件环境（性能参数，PC3070）

- GPU：NVIDIA GeForce RTX 3070 Ti Laptop GPU，显存 8,192 MiB（8 GB），驱动 621.47，CUDA UMD 13.5。
- CPU / 内存：12th Gen Intel Core i7-12700H（20 个逻辑处理器），15.7 GiB 内存，Windows。
- 软件：`ml` conda 环境，Python 3.13.18，torch 2.15.0+cu134（CUDA 13.4），transformers 5.27.1，bitsandbytes 0.51.0，accelerate 1.16.0，flash-linear-attention 0.6.2，triton-windows 3.9.0.post30，numpy 2.5.5 / pandas 3.1.2 / pyarrow 26.0.1 / PyYAML 6.0.5 / scipy 1.18.1。
- 模型与实测开销：Qwen3.5-0.8B BF16（权重文件约 1.75 GB；加载总参数 752,611,969，LoRA 路线 754,037,377）；HF 变体训练峰值显存 5.46–5.55 GB；单 seed exp3 墙钟约 1 h 54 min（6 变体，早停）；路线 A 提特征（1,454 条）提取循环 59.1 s（端到端约 70 s，1024 维）；单 seed exp1/exp2/exp4 训练合计约 18 min。

## 当前状态（2026-12-30，本机 RTX 3070 Ti Laptop 8GB + Qwen3.5-0.8B BF16）

- **仅 seed `20261222` 完成 exp1–exp4**；其余 4 个冻结 seed（`261230, 27, 823, 9102`）未运行（队列保留）。结果、评分、结论与产物路径见 [results_cn.md](results_cn.md)。
- 关键结果（单 seed 点估计）：exp1 `ours_nwp` 13.615% 最低，PatchTST 15.049%、CrossVar 16.007%、Time-LLM 15.175%、`ours_hist` 14.021%；exp2 `ablation_concat_fusion` 12.426% 最佳（比 `ours_full` 13.646% 低 1.224 pp），`no_llm` 14.415%；exp3 `random_backbone_b` 12.401% 最佳、`route_hf_lora` 12.566%、`random_features_a` 12.665%、`random_backbone_c` 12.900%、`route_cache` 13.666%、`route_hf_frozen` 14.345%。随机特征/随机主干对照在路线 A/B 优于预训练对照，仅路线 C LoRA 相对其随机主干有小幅显著优势；证据不支持“预训练 LLM 语义权重是主要增益来源”。
- 检查：`py_compile`（30 个文件）、`run_demo.py` 10/10、`run_exp.py --check-plan`、`run_exp.py --demo`、`run_demo.py --lint-only`、`scripts/repo_check.py` 均通过；独立复算 17 模型 max_abs_diff=0.0。

## 目录与脚本

- `run_exp.py`：统一实验 CLI（`--list`、`--check-plan`、`--demo`、`--exp`、`--run-dir`、`--seeds`，拒绝覆盖已有目录；`--seeds` 逗号分隔，缺省为 `training.seeds` 全部）。
- `extract_feat.py`：路线 A 离线提示特征提取（`--from-pvod`、`--limit`、`--resume-from`、`--mock`；`extract.backend=hf_local` 使用本地 HF safetensors，HTTP 接口保留兼容）。
- `lr_range.py`：cache/frozen 路线指数 LR range test（输出 CSV/JSON/曲线图；用于本机学习率定标）。
- `run_demo.py`：本地验证套件（10 组：lint、配置校验、core 兼容、提示/站点、PVOD 窗口、LoRA/门控梯度、提取器 CLI、外部 NWP 分支、全实验 runner demo、可选 tiny Qwen3.5 接口）；`--lint-only` 仅做静态检查。
- `fetch_model.py`：基于 `curl.exe` 的 HF 权重下载器（`--endpoint hf|hf-mirror|modelscope`、断点续传、哈希校验、`--no-proxy`）；`gguf_meta.py`：只读 GGUF 头检查。
- `src/`：`config`、`bundle`、`datasets`、`sampling`、`site`、`prompting`、`prompt_controls`、`encoders`、`lora`、`backbones`、`models`、`baselines_nn`、`registry`、`trainer`、`metrics_eval`、`experiments`、`runner`、`artifacts`、`estimator`、`param_match`、`demo_data`。

## 用法

```bash
# 静态检查与离线 demo
python -X utf8 projects/llm_short_term_pv/run_demo.py --lint-only
python -X utf8 projects/llm_short_term_pv/run_demo.py
python -X utf8 projects/llm_short_term_pv/run_exp.py --check-plan
python -X utf8 projects/llm_short_term_pv/run_exp.py --demo

# 路线 A 提特征（本机已生成 reports/cache/qwen35_0p8b_prompts_1454.npz）
python -X utf8 projects/llm_short_term_pv/extract_feat.py --from-pvod \
    --out projects/llm_short_term_pv/reports/cache/qwen35_0p8b_prompts_1454.npz

# 正式实验（--seeds 限定计划内的 seed；--exp 1,2,4 与 3 分别运行）
python -X utf8 projects/llm_short_term_pv/run_exp.py --exp 1,2,4 --seeds 20261222 \
    --run-dir projects/llm_short_term_pv/reports/runs/<new_dir>
python -X utf8 projects/llm_short_term_pv/run_exp.py --exp 3 --seeds 20261222 \
    --run-dir projects/llm_short_term_pv/reports/runs/<new_dir>
```

## 输出布局（`reports/`，本地数据）

- `runs/final_s20261222_exp{1,2,3,4}/`：seed 20261222 最终结果（preds/meta/metrics/CI/contrasts/timing/summary；preds 本地保留、Git 忽略）。
- `runs/single_seed_metrics_overall.csv`、`single_seed_scores.csv`、`single_seed_contrasts.csv`、`single_seed_timing.csv`、`single_seed_exp4_strata.csv`、`single_seed_exp4_contrasts.csv`、`single_seed_pairwise_exp3.csv`、`seed_consistency_audit.csv`：单 seed 汇总指标/评分/配对差/分层/一致性审计。
- `cache/qwen35_0p8b_prompts_1454.npz`：路线 A 提示嵌入缓存（1,454×1024；sha256=`f1b0b37c163aab83cfe7038d827f20b0e05b6dab8dc7b1d7e6211ab95aea6880`）。
- `smoke/R1_lr_range_0p8b/`：LR range test 与 LoRA 短确认记录（`lr_range_cache.csv/json`、`lr_range_hf_frozen.csv/json`、`lora_confirm_2e4.json`）。
- 运行目录只新建不覆盖；R1 统计修复只复用已保存预测重算指标，最终结果从 r1b/exp3_r1 复制汇总而来；预测复用按 `tag+label+seed` 精确匹配。

## 环境说明

- `ml` 环境：Python 3.13，torch 2.15.0+cu134，transformers 5.27.1，bitsandbytes 0.51.0，accelerate 1.16.0，flash-linear-attention 0.6.2，triton-windows 3.9.0.post30，numpy/pandas/pyarrow/PyYAML/scipy/tqdm。
- 路线 B/C 使用 HF safetensors（非 GGUF）；路线 C 使用原生 PyTorch LoRA（`src/lora.py`，不依赖 peft）；路线 C 禁止将预测功率反馈为输入（`strategy.autoregressive_power_feedback` 固定 `false`）。
- 本机执行说明：在 DSH workspace-write 沙箱下，Python 3.13 `tempfile` 以 0o700 生成目录不可写会导致 Triton 首次编译失败；本机用临时启动器（`tmp/_launch.py`，Git 忽略）让临时目录继承父权限并把 `TRITON_CACHE_DIR`/`TEMP`/`TMP` 指向工作区 `cache/`；该设置只影响执行环境，不改模型、数据或指标。

## License

MIT（与 `renewable-power-forecasting` 仓库一致）。

Last Updated: 2026-12-30
