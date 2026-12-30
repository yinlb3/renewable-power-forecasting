# LLM-Based Short-Term PV Power Forecasting

Qwen3.5 LLM+NWP 情景条件短期光伏功率预测子项目（PVOD v5，7 天 168 h 多步、10 站联合建模，路线 A/B/C 与随机对照）。仅使用深度模型基线，非深度模型不参与对比。

## 文档入口（每个主题只保留一份）

- **实验计划（唯一）**：[research_plan_cn.md](research_plan_cn.md) — 研究问题、冻结超参、数据口径、实验分组、执行/验收流程与时间线。
- **结果与结论（唯一）**：[results_cn.md](results_cn.md) — 5 seed 有效性审计、评分、实验结果、分析结论与科研创新性排序、工程/trick 发现、局限、产物路径。
- **文献索引与阅读笔记**：[literature/阅读笔记索引与下载清单_cn.md](literature/阅读笔记索引与下载清单_cn.md)（2026-12-30 新增 14 篇 prompt/各向异性/基线核查笔记与 6 篇 PVOD 侧对应笔记，入口见 [literature/README.md](literature/README.md)；单份资产登记 `literature/catalog/literature_assets_20261230.json`、参考代码清单 `literature/catalog/github_refs_20261230.json`）
- **核查与扩展实验报告（2026-12-30）**：[reports/audit/AUDIT_cn.md](reports/audit/AUDIT_cn.md)
- **配置**：[config.yaml](config.yaml) 为冻结配置；`config.local.yaml`（gitignored）仅覆盖本机路径/seed/学习率。

> **文档整理说明**：原分轮复核记录（`reports/reviews/*`）、运行时估算（`reports/estimates/*`）、单 seed/汇总分报告（`reports/formal_run_2b_*.md`）、旧计划表与审稿笔记，以及非本机 smoke 产物和首 seed 重复训练目录已移入回收站。原因是这些文档包含已被 5 seed 结果覆盖的过时结论或非本机内容，且同一主题存在多份副本；现工作区只保留唯一的计划文档 `research_plan_cn.md` 与唯一的结果文档 `results_cn.md`，原始数据保留在 `reports/runs/`、`reports/cache/`、`reports/smoke/R1_lr_range_2b/`，旧内容可在 Git 历史或回收站中追溯。

## 本机硬件与软件环境（性能参数）

- GPU：NVIDIA GeForce RTX 4080 SUPER，显存 16,376 MiB（16 GB），驱动 621.47，CUDA UMD 13.5。
- CPU / 内存：Intel Core i7-14700KF（20 核 / 28 线程），32 GB 内存（31.8 GiB 可见），Windows。
- 软件：`ml` conda 环境，Python 3.13.18，torch 2.15.0+cu134（CUDA 13.4），transformers 5.27.1，bitsandbytes 0.51.0，accelerate 1.16.0，flash-linear-attention 0.6.2，triton-windows 3.9.0，numpy 2.5.5 / pandas 3.1.2 / pyarrow 26.0.1。
- 模型与实测开销：Qwen3.5-2B BF16（文本主干 1.882B 参数 / 3.51 GiB）；HF 变体训练峰值显存 11.3 GB；单 seed exp3 约 30–45 min；路线 A 提特征（1,454 条）51.4 s；5 seed 总计约 3.5 h。

## 当前状态（2026-12-30，本机 RTX 4080 SUPER 16GB + Qwen3.5-2B BF16）

- 全部 5 个冻结 seed（`20261222, 261230, 27, 823, 9102`）均完整完成 exp1–exp4；结果、评分与结论见 [results_cn.md](results_cn.md)。
- 关键结果（5 seed 均值）：exp1 `ours_nwp` 13.42±0.78%，PatchTST 15.87±0.81%、CrossVar 16.76±0.44%、Time-LLM 15.75±0.80%；exp3 LoRA 12.29±0.09%、cache 13.42±0.77%、frozen 12.76±0.21%，随机主干对照 12.32–12.42%（B/C 预训练主干无显著优势；路线 A 预训练嵌入相对随机特征跨 seed 不稳定）。
- 检查：`py_compile`、`run_demo.py` 10/10、`run_exp.py --check-plan`、`run_demo.py --lint-only`、`scripts/repo_check.py` 均通过。

## 目录与脚本

- `run_exp.py`：统一实验 CLI（`--list`、`--check-plan`、`--demo`、`--exp`、`--run-dir`，拒绝覆盖已有目录）。
- `extract_feat.py`：路线 A 离线提示特征提取（`--from-pvod`、`--limit`、`--resume-from`、`--mock`；`extract.backend=hf_local` 使用本地 HF safetensors，HTTP 接口保留兼容）。
- `run_demo.py`：本地验证套件（10 组：lint、配置校验、core 兼容、提示/站点、PVOD 窗口、LoRA/门控梯度、提取器 CLI、外部 NWP 分支、全实验 runner demo、可选 tiny Qwen3.5 接口）；`--lint-only` 仅做静态检查。
- `fetch_model.py`：基于 `curl.exe` 的 HF 权重下载器（`--endpoint hf|hf-mirror|modelscope`、断点续传、哈希校验、`--no-proxy`）；`gguf_meta.py`：只读 GGUF 头检查。
- `src/`：`config`、`bundle`、`datasets`、`sampling`、`site`、`prompting`、`prompt_controls`、`encoders`、`lora`、`backbones`、`models`、`baselines_nn`、`registry`、`trainer`、`metrics_eval`、`experiments`、`runner`、`artifacts`、`estimator`、`param_match`、`demo_data`。

## 用法

```bash
# 静态检查与离线 demo
python -X utf8 projects/llm_short_term_pv/run_demo.py --lint-only
python -X utf8 projects/llm_short_term_pv/run_demo.py
python -X utf8 projects/llm_short_term_pv/run_exp.py --check-plan

# 路线 A 提特征（本机已生成 reports/cache/qwen35_2b_prompt_cache.npz）
python -X utf8 projects/llm_short_term_pv/extract_feat.py --from-pvod \
    --out projects/llm_short_term_pv/reports/cache/qwen35_2b_prompt_cache.npz

# 正式实验（需本地 config.local.yaml；--exp 1,2,3,4）
python -X utf8 projects/llm_short_term_pv/run_exp.py --exp 1,4 \
    --run-dir projects/llm_short_term_pv/reports/runs/<new_dir>
```

## 输出布局（`reports/`，本地数据）

- `runs/final_s20261222_exp{1,2,3,4}/`：首 seed 最终结果（preds/meta/metrics/CI/contrasts/timing/summary）。
- `runs/formal_s{261230,27,823,9102}/`：其余 4 个 seed 完整结果（exp1–exp4 同一目录）。
- `runs/all_seeds_*.csv`、`seed_consistency_audit.csv`：5 seed 汇总指标/评分/配对差/分层/一致性审计。
- `cache/qwen35_2b_prompt_cache.npz`：路线 A 提示嵌入缓存（1,454×2048）。
- `smoke/R1_lr_range_2b/`：LR range test 记录。
- 运行目录只新建不覆盖；中断恢复时通过 `ArtifactReuse` 按 `tag+label+seed` 复用已完成变体。

## 环境说明

- `ml` 环境：Python 3.13，torch 2.15.0+cu134，transformers 5.27.1，bitsandbytes 0.51.0，flash-linear-attention 0.6.2，triton-windows 3.9.0，numpy/pandas/pyarrow/PyYAML/scipy/tqdm。
- 路线 B/C 使用 HF safetensors（非 GGUF）；路线 C 使用原生 PyTorch LoRA（`src/lora.py`，不依赖 peft）；路线 C 禁止将预测功率反馈为输入（`strategy.autoregressive_power_feedback` 固定 `false`）。

## V2 运行与新增脚本（2026-12-31）

- `run_v2.py`：v2 统一协议 runner（`--protocol per_station|global_calendar`，`--base-yaml config_v2_base.yaml`，`--seeds`，`--exp 1,2,3,4`，`--resume` 复用同目录已完成产物，`--mode list`）。输出 `v2_main_s<seed>/` 或 `v2_gc_s<seed>/`。
- `config_v2_base.yaml`：v2 统一超参覆盖（lr=1e-4, wd=0, dropout=0.1, d_model=128, center_l2）；`config_v2_extra.yaml`：seed 2–5 列表。
- `stats_v2.py`：5 seed 平均预测 + 日块 bootstrap、配对差 CI、Holm/BH 校正。
- `trad_baselines_v2.py`：传统基线统一口径（LGBM/Ridge/气候/持续性，两协议）。
- `prompt_diversity.py`：提示模板数/字符 Jaccard/token 长度/嵌入有效秩与线性探针。
- `reports/audit/stage2_check.py`：阶段检查（17 项）；`reports/audit/hpo_v2.py`：验证集 HPO 复核；`reports/audit/verify_v2_run.py`：run 目录独立审计。
- 缓存：`reports/cache/qwen35_2b_prompt_cache_gc_merged.npz`（1527×2048，旧 1454 + gc 73 合并）。

## License

MIT（与 `renewable-power-forecasting` 仓库一致）。

Last Updated: 2026-12-30
