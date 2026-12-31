# 基于 LLM 情景条件的光伏出力预测：原 7 天实验计划（已撤回，仅备查）

> **撤回声明（2026-12-31）**：本文件原为 v2 7 天统一协议的执行计划，现**整体撤回，不再执行**。
> 撤回原因是 PVOD 表内无单次起报连续 7 天 NWP，原 7 天窗口由 7 次不同起报的日前预报拼接而成，导致预测发起时刻尚不可得的未来起报进入输入。原 `results_cn.md` 结果一并撤回并从 Git 移除。
> 当前修订为 PVOD 日前 1 天口径（遵循 NC 文献窗口取数、10 站跨站共享建模），现行本地交付见 `paper/manuscript/论文_v4.md`（未跟踪）与 [README.md](README.md)。历史与撤回记录统一见 [../../ARCHIVE_cn.md](../../ARCHIVE_cn.md)。

## 1. 研究定位与问题

- 任务：在公共数据 PVOD v5 上做发电侧短期光伏出力预测（未来 7 天 168 h 逐 15 min 多步、10 站联合建模）。
- 核心范式：**“LLM 只做气象情景条件编码，数值预测模块负责时序回归”**——LLM 只读取中文情景提示文本并输出条件向量，经门控 FiLM 注入承担预测主体的数值模块，不直接输出预测数值。
- 默认主模型：方案C（LoRA 适配 Qwen3.5-2B）。同时以方案A（离线编码）与方案B（冻结主干）作为耦合方式对照。
- 研究问题：
  1. 情景条件编码框架相对深度基线（PatchTST、CrossVar 等本文实现）与传统统计基线是否取得更低误差？
  2. 三种条件向量获取方式（离线缓存、冻结主干、LoRA 微调）的精度—耗时—缓存依赖权衡如何？
  3. 在 LoRA 主模型上，情景条件编码模块、站点条件、门控 FiLM、提示与样本的对应关系各贡献多少？预训练主干相对随机初始化主干是否有优势？
  4. 历史出力、静态提示文案是否带来额外收益？

## 2. 数据、切分与输入口径

- 数据：PVOD v5（10 站，15 min，2018-07 至 2019-06），同期 NWP 7 变量（总辐照、直射辐照、温度、湿度、风速、风向、气压）。
- 切分：`per_station` 主协议（按站时间顺序 70%/10%/20%，两侧 96 步即 1 天隔离带）。支持 `global_calendar` 作为可选扩展协议。
- 窗口：T=672（7 天 × 96 步），训练步长 1 天滑动，验证/测试按 7 天不重叠分段（尾块补齐置无效）；训练/验证/测试分别为 1,908 / 42 / 84 窗口，测试白天评价点 29,090（560 站点-日）。
- 数值序列输入（18 维）：7 维缩放 NWP + 9 维太阳几何/年周期/倾面辐照与电池温度特征 + 2 维时间位置特征；站点静态特征 8 维。
- 气象情景提示：场站背景段（由站点元数据生成）+ 气象统计段（未来 NWP 平均晴空指数、波动系数、爬坡系数与四类情景短语）+ 任务指令，上限 128 词元。
- 主设置不使用历史出力；`data.include_history_power=True` 仅作为消融扩展变体。

## 3. 模型方案与固定超参

| 项目 | 当前统一设置 |
|---|---|
| 数值预测模块 | Patch-Transformer：patch 24/24，模型维度 128，4 头，2 层，dropout=0.1 |
| 情景条件编码模块 | Qwen3.5-2B 文本解码器（语言模型主干）+ 8 个软提示 token + 掩码平均池化 + 线性投影 W_p（到 128 维） |
| 融合接口 | 站点静态特征经投影为 s，与情景条件向量 e 相加得 c，经零初始化门控 FiLM 调制数值隐表示 |
| 方案A（`cache`） | 离线池化嵌入缓存，训练时只优化 W_p 与下游网络；嵌入 `center_l2`（训练集均值去均值 + L2） |
| 方案B（`hf_frozen`） | 冻结语言模型主干，训练软提示、W_p 与下游网络 |
| 方案C（`hf_lora`，默认） | 方案B 基础上注入 LoRA 低秩增量 |
| LoRA `L0_baseline` | r=8、α=8、`lora_dropout=0`、目标 `q_proj/k_proj/v_proj/in_proj_qkv`（不含 `o_proj`） |
| 训练统一超参 | AdamW，`lr=1e-4`，`weight_decay=0`，batch=8，epochs≤30，patience=6，warmup 3%，确定性内核；所有变体统一，不做逐模型调参 |
| 训练损失与评价 | 白天时段（太阳天顶角 <85° 且观测有效）归一化出力 MSE；主评价指标 nRMSE（容量归一化） |

## 4. 实验分组与产物目录

所有正式运行写入新的运行目录（拒绝覆盖已有目录；续跑用显式 `--resume` / `--skip-existing` 参数）。当前主线汇总已在 Git 跟踪，后续新增目录按 `.gitignore` 规则只留本地。

| 组别 | 变体与入口脚本 | 当前标准输出目录（已在库汇总） |
|---|---|---|
| 主实验 exp1–4 | `run_v2.py`（`patchtst/cross_var/time_llm/ours_nwp/ours_hist`；方案A 消融组；方案A/B/C 与随机对照；分层复用） | `reports/runs/v2_main_s20261222/` |
| LoRA 主模型消融 | `lora_ablation.py`（`lora_full`、`static`、`hist`、`concat`、`shuffled`、`no_site`、`no_llm` 共 7 组） | `reports/runs/v2_lora_abl_s20261222/` |
| LoRA 超参对照（已完成） | `run_lora_cmp.py`（L1）、`run_lora_v2exp.py`（L2/L3） | `reports/runs/v2_lora_lit_s20261222/`、`reports/runs/v2_lora_exp/` |
| 可选传统基线（本地运行） | `trad_baselines_v2.py`（Ridge、LightGBM、气候态、持续性） | 本地 `reports/extensions/trad_v2_per_station/`（不入 Git） |

可选扩展（非当前结论前提，须用户要求才启动）：其他 seed（seed 2–5 等）重复、`global_calendar` 双协议对照、stride 7 去重叠、现代时序基础模型基线、同底座 LLM 直接预测基线、混合残差校正方案。

## 5. 配置分层与运行命令

- 基础配置：`config.yaml` 提供全部显式键（不改默认语义）；`config_v2_base.yaml` 覆盖 v2 统一超参；`config_v2_lora.yaml` 与 `config_v2_lora_combo.yaml` 仅对应已完成的 L1/L2 试验记录；`config_v2_extra.yaml` 为可选多 seed 列表。
- 本机覆盖：通过本地 `config.local.yaml`（Git 忽略）覆盖 `model.model_name_or_path`（本地 Qwen3.5-2B 权重路径）与 `model.cache_npz_path` 等路径；文档与代码不硬编码个人盘符路径。
- 预训练模型：Qwen3.5-2B BF16（HF safetensors，非 GGUF），LoRA 为自写原生 PyTorch 实现（`src/lora.py`），禁止功率自回归反馈。

```bash
# 主实验（v2 统一协议，指定新运行目录）
python -X utf8 projects/llm_short_term_pv/run_v2.py --protocol per_station \
    --run-dir projects/llm_short_term_pv/reports/runs/<new_v2_run>

# LoRA 主模型消融（输出目录须为新目录）
python -X utf8 projects/llm_short_term_pv/lora_ablation.py \
    --run-dir projects/llm_short_term_pv/reports/runs/<new_lora_abl_dir>

# 阶段检查、独立复算与提示词多样性核查
python -X utf8 projects/llm_short_term_pv/reports/audit/stage2_check.py
python -X utf8 projects/llm_short_term_pv/reports/audit/verify_v2_run.py \
    --run-dir projects/llm_short_term_pv/reports/runs/v2_main_s20261222
python -X utf8 projects/llm_short_term_pv/prompt_diversity.py
```

## 6. 验收标准与本地产物约定

1. 训练/验证/测试窗口无交集、隔离带 ≥96 步；标准化与 `center_l2` 均值仅由训练集拟合；提示统计只用未来 NWP 与站点元数据。
2. `ArtifactReuse` 校验配置与数据指纹，`reuse=false` 或指纹匹配才可复用；每个测试预测文件 29,090 行、键唯一、无 NaN，独立复算 nRMSE 差为 0。
3. 多对比做 2,000 次日块配对重抽样并报告 Holm/BH 校正；单 seed 结果不得包装成跨 seed 稳定结论；历史作废结果不与 v2 混排。
4. 训练历史默认只保留内存最优权重不自动写盘；若未来需落盘模型权重，统一保存到本地忽略目录 `local_models/runs/`（命名 `<日期>_<项目>_<协议>_<变体>_<seed>`），模型权重与 `.npz` 缓存一律不提交 Git。
