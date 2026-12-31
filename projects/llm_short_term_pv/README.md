# LLM-Based Short-Term PV Power Forecasting

基于 Qwen3.5-2B 气象情景条件与 LoRA 适配的短期光伏出力预测子项目（PVOD v5，7 天 168 h 多步、10 站联合建模）。当前主视角为方案C（LoRA），方案A（离线编码）与方案B（冻结主干）作使用方案对照。

## 文档入口

- **当前实验计划**：[research_plan_cn.md](research_plan_cn.md) — v2 协议口径、模型方案、固定超参、实验分组与运行规范。
- **当前结果与结论**：[results_cn.md](results_cn.md) — 主实验、LoRA 超参定论与 LoRA 主模型消融的现行结果（唯一有效结果文档）。
- **历史与作废归档（仅备查）**：[../../ARCHIVE_cn.md](../../ARCHIVE_cn.md) — 第一轮 5 seed、旧审计、作废单 seed 等历史记录集中于此，禁止作为当前结论引用。
- **文献索引**：[literature/README.md](literature/README.md) 与 [阅读笔记索引与下载清单](literature/阅读笔记索引与下载清单_cn.md)。
- **配置**：`config.yaml` 为基础配置；`config_v2_base.yaml` 为 v2 统一超参覆盖；本机私有覆盖用 `config.local.yaml`（Git 忽略）。

## 当前核心结论（v2 协议，固定运行用于复现）

- 所提 LoRA 模型整体 nRMSE 为 **12.098%**（η=87.902%，站-日合格率 93.214%），低于 PatchTST（13.751%）与 CrossVar（14.968%）等本文统一实现基线；方案A（离线编码）与方案B（冻结主干）分别为 12.244% 与 12.646%。
- LoRA 相对冻结主干低 0.548 pp（波动范围 0.253～0.828 大于 0）；与方案A 差 0.146 pp 未达统计显著，选 LoRA 还因其训练快于方案B、免离线缓存维护。
- LoRA 主模型消融表明：去情景编码、去站点、打乱提示、去门控改拼接分别使 nRMSE 相对统一 12.098% 基准升高 2.188、1.311、1.279、1.010 个百分点，而静态提示与历史出力无正增益；随机初始化 LoRA 主干比预训练主干高 0.523 pp，支持预训练表示先验在低秩微调下的作用。
- 基线口径说明：`time_llm` 是无预训练 LLM 的原型重编程实现，已从论文剔除；`patchtst` 与 `cross_var` 为本文统一实现，非官方复现。传统基线中的 LightGBM 仅在实验记录中备查，当前论文稿未采用。

## 环境与模型

- Python `>=3.13,<3.14`（依赖见根目录 `requirements.txt`），PyTorch（CUDA）与 Transformers；本地模型路径通过 `config.local.yaml` 指定，不硬编码个人盘符路径。
- 参考硬件与实测开销：RTX 4080 SUPER 16 GB 上，Qwen3.5-2B BF16 文本主干约 1.88B 参数；HF 方案训练峰值显存约 11.3 GB；LoRA 单次训练约 370 s，冻结主干约 789 s，离线缓存路线训练约 42 s（离线提特征约 51 s）。
- 方案B/C 使用 HF safetensors；LoRA 为自写原生 PyTorch 实现（`src/lora.py`），不依赖 peft，且不使用功率自回归反馈。

## 目录与脚本职责

- **当前主运行脚本**：
  - `run_v2.py`：v2 统一协议主 runner（`--protocol per_station|global_calendar`，`--exp 1,2,3,4`，`--seeds`，`--run-dir`，`--resume`，`--mode list`）。
  - `lora_ablation.py`：LoRA 主模型 7 变体消融 runner（`--run-dir` 必填，支持 `--skip-existing` 断点复用）。
  - `run_lora_cmp.py`、`run_lora_v2exp.py`：LoRA 文献默认超参试验（L1–L3）复现脚本（对应保留的 `config_v2_lora.yaml`、`config_v2_lora_combo.yaml`）。
  - `stats_v2.py`、`prompt_diversity.py`、`trad_baselines_v2.py`：多 seed 统计/提示词多样性分析/传统基线评估工具。
- **通用基础与自检**：
  - `extract_feat.py`：离线提示嵌入提取（`--from-pvod`，支持断点续提）。
  - `run_demo.py`：离线自检套件（10 项检查，`--lint-only` 仅做静态检查）。
  - `run_exp.py`：早期基于 `ExperimentRunner` 的通用实验计划自检 CLI（保留 `--check-plan`、`--list`、`--demo` 与 `--exp` 接口；**当前正式结果一律使用 `run_v2.py`**）。
  - `fetch_model.py`、`gguf_meta.py`：模型权重下载辅助与 GGUF 头信息检查工具。
  - `src/`：配置、数据包、数据集、提示构造与控制、编码器、LoRA、模型、基线、训练器、指标与产物复用等核心模块（当前与通用自检脚本共用，保持完整）。
- **验证脚本（位于 `reports/audit/` 但已跟踪入库）**：`stage2_check.py`（17 项阶段检查）、`verify_v2_run.py`（独立复算与指纹审计，`--run-dir` 必填）、`hpo_v2.py`（验证集超参复核）。

## 运行示例（均在仓库根目录执行，输出到新目录）

```bash
# 静态自检与计划检查
python -X utf8 projects/llm_short_term_pv/run_demo.py --lint-only
python -X utf8 projects/llm_short_term_pv/run_exp.py --check-plan
python -X utf8 scripts/repo_check.py

# 离线提示嵌入提取（方案A 缓存，本地保存）
python -X utf8 projects/llm_short_term_pv/extract_feat.py --from-pvod \
    --out projects/llm_short_term_pv/reports/cache/qwen35_2b_prompt_cache.npz

# v2 主实验（指定新运行目录）
python -X utf8 projects/llm_short_term_pv/run_v2.py --protocol per_station \
    --run-dir projects/llm_short_term_pv/reports/runs/<new_v2_run>

# LoRA 主模型消融（指定新运行目录）
python -X utf8 projects/llm_short_term_pv/lora_ablation.py \
    --run-dir projects/llm_short_term_pv/reports/runs/<new_lora_abl_dir>

# 独立复算与阶段检查
python -X utf8 projects/llm_short_term_pv/reports/audit/verify_v2_run.py \
    --run-dir projects/llm_short_term_pv/reports/runs/v2_main_s20261222
python -X utf8 projects/llm_short_term_pv/reports/audit/stage2_check.py
```

## 产物与 Git 跟踪边界

- `reports/runs/v2_main_s20261222/`、`reports/runs/v2_lora_abl_s20261222/`、LoRA 超参试验汇总、`reports/audit/` 的现行验证脚本等**已在 Git 中保留跟踪**，支撑结果复核。
- `.gitignore` 中设有 `**/reports/`：**今后 `reports/` 目录下新生成的任何文件默认只留本地、不提交 Git**。预测 `.parquet`、提示缓存 `.npz`、模型权重 `local_models/` 一律只在本地。

## License

MIT（与 `renewable-power-forecasting` 仓库一致）。

Last Updated: 2026-12-31
