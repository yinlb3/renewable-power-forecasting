# LLM-Based PV Output Forecasting

基于 Qwen3.5-2B 气象情景条件与 LoRA 适配的光伏出力预测子项目（PVOD v5，日前 1 天、10 站跨站共享建模）。原 7 天 168 h 口径已于 2026-12-31 撤回。

## 文档入口

- **历史实验计划（已撤回，仅备查）**：[research_plan_cn.md](research_plan_cn.md) — 原 v2 7 天协议口径与运行规范。
- **撤回与历史归档（仅备查）**：[../../ARCHIVE_cn.md](../../ARCHIVE_cn.md) — 第一轮 5 seed、v2 7 天口径、旧审计与作废实验记录，禁止作为当前结论引用。
- **当前修订交付（本地未跟踪）**：手稿 `paper/manuscript/论文_v4.md`（及同名 `.docx`、`.pdf`），数据与模型结果在 `projects/llm_short_term_pv/reports/runs/nc10_1d_v3_batch1/`。以上均为本地路径，不入 Git。

## 当前口径与阶段性事实（1 天 NC 窗口取数、10 站共享、统一日历切分）

- 数据取数遵循 PVOD 原文与 Zhang 等（Nature Communications, 2026, Cross-Unet）窗口规则：历史 96 步（6 个 LMD 实测气象 + 历史出力标幺值）与未来 96 步对齐 6 个 NWP 变量，含缺时间戳的窗口整窗舍弃不填补，统一日历 80%/10%/10% 切分（测试 297 个站-日、白天评价点 15,924 个）。
- 出力以装机容量为基准值化为标幺值（P/C），气象变量采用训练段共享均值与标准差标准化。训练损失在全部 96 个时段计算，早停与指标在白天时段统计。
- 现行表格以 `paper/manuscript/论文_v4.md` 及运行目录 `paper_tables/` 中的实测汇总为准；7 天 v2 的旧指标（12.098% 等）一律作废不引用。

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
