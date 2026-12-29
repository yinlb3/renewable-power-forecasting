# 实验方案与预计耗时表（2026-12-30）

## 1. 统一实验设置

- 数据：PVOD v5，10 站，按站时间顺序 70/10/20 切分，`embargo_steps=96`（1 天）；
  训练 1,908 个 7 天窗口，验证 264 个站点-日（约 42 窗口），测试 560 个站点-日（约 84 窗口）。
- 输入：7 天 15 min NWP（672 步）+ 站点/时间/几何特征；`ours_hist` 另加截点前 4 天历史功率。
- 训练：batch=8（239 步/epoch），epochs=30，patience=6；**seed 顺序 `20261222`、`261230`、`27`、`823`、`9102`，优先完整完成 20261222**；
  硬件 RTX 3070 Ti Laptop 8GB；模型规模 0.8B（本机）；4B 需 ≥16GB 显存另行试运行验证。
- 指标：主指标 `nrmse_cap_pct`（白天点，对全部测试样本直接计算），辅以 RMSE_MW、
  MAE_MW、nMAE_cap、R²；保留 bootstrap 95% CI（`n_boot=2000`，约 0.1 s）与配对差；
  DM 本轮暂不输出（`dm_lag` 仅保留记录）。
- 共享前置：路线 A 离线提特征共 1,454 个唯一提示，约 **69 min**（只做一次，供所有缓存类变体使用）。

## 2. 实验分组、变体与预计时间（单 seed，30 epoch 上限）

| 实验 | 变体 | 相对完整模型的改动 | 预计时间 |
|---|---|---|---:|
| **实验 1：深度基线对比**（5 个变体） | PatchTST | 外部深度基线 | 1.85 min |
| | CrossVar（iTransformer 风格） | 外部深度基线 | 1.91 min |
| | Time-LLM 变体（原型重编程） | 外部深度基线 | 1.59 min |
| | `ours_nwp`（主模型） | 完整模型，NWP-only，缓存路线 A | 2.46 min |
| | `ours_hist`（扩展输入设置，单列） | 完整模型 + 截点前历史功率 | 约 2.46 min |
| | **小计** | | **约 10 min** |
| **实验 2：消融与 LLM 贡献分析**（6 个变体） | `ours_full`（参考模型） | 完整模型（FiLM，cache，自适应提示） | 约 2.5 min |
| | `static_prompt` | 动态情景提示换为固定文本 | 约 2.5 min |
| | `no_site` | 去掉数值站点特征与提示中的站点背景 | 约 2.5 min |
| | `no_llm` | 去掉 LLM 支路，换参数量匹配的 Transformer（差 6 参数） | 约 2.5 min |
| | `concat_fusion` | 局地注入由 FiLM 换为 concat | 约 2.5 min |
| | `shuffled_prompt` | 情景提示跨样本确定性打乱 | 约 2.5 min |
| | **小计** | | **约 15 min** |
| **实验 3：方案 A/B/C 精度—效率权衡**（6 个变体） | `route_cache`（方案 A） | 离线 LLM 特征缓存 + 小下游网络 | 约 2.5 min |
| | `random_features_a`（A 随机对照） | 同维随机特征替代预训练嵌入 | 约 2.5 min |
| | `route_hf_frozen`（方案 B） | 冻结 0.8B 主干 + 软提示/投影端到端 | 62.1 min |
| | `route_hf_lora`（方案 C） | 方案 B + 原生 LoRA | 62.1 min |
| | `random_backbone_b`（B 随机对照） | 同结构随机初始化主干，走 B 路线 | 62.1 min |
| | `random_backbone_c`（C 随机对照） | 同结构随机初始化主干，走 C 路线 | 62.1 min |
| | **小计** | cache 类约 5 min + HF 类 4×62.1 min | **约 4.23 h** |
| **实验 4：NWP 条件分层评估** | 零训练，复用实验 1 已存预测（可跨进程磁盘复用） | 按 lead_day / NWP 晴空指数分层统计 | 秒级 |

**总预计时间**
- 30 epoch 满额上限：提特征 69 min + 实验 1–3 约 4.5 h + 加载/首次编译约 9 min
  ≈ **6.0 小时**（首 seed）。
- 若早停到约 10 epoch：训练部分约为 1/3，加提特征共约 **3 小时**。
- 实际预计 **3–6 小时**；之后每个额外 seed 约 **4.8 小时**（特征提取共享）。

## 3. 分组合理性检查

1. **实验 1（深度基线对比）**：只回答“相对基线是否有增益”；`ours_hist` 带历史功率，
   与纯 NWP 基线不同输入，因此表中单独标注、不与基线混排名。
2. **实验 2（消融与 LLM 贡献分析）**：全部是“完整模型（cache/FiLM）逐项去掉或替换一个因素”，
   共 6 个变体（完整模型 + 5 个消融）；`no_profile` 已删除（`use_profile` 无实现、
   三篇参考文献也无对应特征）；`no_site` 同时关闭数值站点特征与提示中的站点背景；
   `no_llm` 已做参数量对齐，`shuffled_prompt` 与 `static_prompt` 分别测
   “语义是否匹配”和“是否存在动态情景”；不再包含任何 HF 主干变体，分组干净。
3. **实验 3（方案 A/B/C 精度—效率权衡）**：A/B/C 三种路线与对应的随机对照（A 随机特征、
   B/C 随机初始化主干）放在同一组，独占所有 HF 主干训练；与其他实验无交叉变体。
4. **实验 4（分层评估）**：零训练，只消费已存预测；已补上可独立运行的磁盘复用（配置
   `experiments.artifacts.source_dirs` 指向实验 1 运行目录即可）。
5. **共享锚点说明**：`ours_nwp`（实验 1）、`ours_full`（实验 2）、`route_cache`（实验 3）
   实质是同一完整模型的跨实验参照；但现有 `ArtifactReuse` 按 `tag + label + seed`
   精确匹配，三者 `tag/label` 不同，**不会跨实验自动复用**，按各自独立训练计入。
   同一 `tag + label + seed` 在中断恢复时可由新的运行目录复用（见第 5 节）。

## 4. 正式实验以外事项完成情况

- 代码重构与复核：`py_compile`、lint 0 issues、`run_exp.py --check-plan`、`run_demo.py` 10/10、
  `run_exp.py --demo` 全部实验通过；实验 4 独立磁盘复用已实测通过。
- 新增加固：`shuffled_prompt`（`PromptControl`）、路线 A 随机特征对照
  （`cache_random_init`）、NoLLM 参数匹配（`TransformerParamMatcher`，1024 维缓存差 6 参数）、
  多 seed 顺序配置（20261222 优先）、bootstrap 可关闭校验（默认仍 2000）、`film_fusion` 重复变体已移除；`no_profile` 已删除。
- 未做/受限：现代基线（Chronos-2/UniCA/PARA-PV 等）因无公开可执行代码/权重未接入，
  仅记录在 `review_notes_cn.md`；4B 在本机 8GB 的 NF4 训练未通过验证（按规则跳过）；
  路线 A 全量特征提取与正式训练尚未启动。

## 5. 正式运行与迭代复核计划（2026-12-30）

### 5.1 目标与完成标准

- 目标：按已冻结配置无人值守完成 LLM 短期光伏正式实验，并保证结果可复现、可核对、
  结论清晰；不以“命令跑完”作为完成，也不预设结论方向。
- 必达条件：至少完整完成 seed 20261222 的 exp1–exp4，且全部产物通过第 5.6 节核对清单；
  每个研究问题给出结果、效应量与区间、限制；允许负结果或非预期结论，但必须清晰可论证。
- 迭代复核最多 20 轮；每轮留下“证据—问题—修改策略—改写代码—重跑—复核结论”记录。
  达到 20 轮仍未收敛时暂停并列出未决项，不得把未验证或未决内容写成完成。
- 其余 seed（261230、27、823、9102）按序排队；仅在前一 seed 完整完成、且时间允许时，
  通过 Goal Runner 的 add-step 追加执行；未执行的 seed 在最终报告中如实列为未运行。

### 5.2 已冻结的超参与口径（2026-12-30 已写入 config.yaml 与对应代码）

| 项目 | 决定 | 依据 |
|---|---|---|
| 模型 | 本机 Qwen3.5-0.8B、BF16；本地目录 | 8GB 显存实测；4B 需另机 |
| Seed | `[20261222, 261230, 27, 823, 9102]` 顺序执行 | 用户指定；首 seed 优先 |
| 提示词 | 场站背景 + 气象输入统计 + 天气情景 + 任务指令 | Time-LLM Prompt-as-Prefix 结构；主文献未公开提示文本 |
| 情景阈值 | rad_low=0.1937、rad_high=0.2527、var_high=1.5592、ramp_high=0.0897（训练段1,908窗口分位数） | 训练段分位数，避免测试集泄漏 |
| 实验 4 分层 | `cs_strata_edges=[0.0, 0.2858, 0.5744, 0.6856, 1.5]`（训练段白天81,281点kt分位数） | 同上；`kt` 定义引 Iqbal/Duffie–Beckman |
| 温度尺度 | `cov_scales` 第 3 项 = 40，电池温度同尺度 | PVOD 温度实测 -19.78～41.09 °C |
| 优化器 | AdamW；常量调度 + 3% 线性 warmup；weight_decay=0.0；梯度裁剪 1.0 | QLoRA 官方脚本（constant/warmup 0.03/wd 0.0）；裁剪沿用 HF 默认 |
| 学习率 | cache 类与 frozen 软提示类各做一次 LR range test 定值；LoRA 类取 QLoRA 官方 lr=2e-4 | Smith LR range test；QLoRA 官方脚本 |
| LoRA | r=8、α=8、dropout=0、仅注意力投影 | LoRA 原文 α=r；目标层受 LoRA/QLoRA 启发 |
| 站点特征 | 仅 PVOD 元数据派生字段；删除 `use_profile`/`profile_quantile`/`no_profile` | PVOD Table 1、NC 论文站点元数据；三篇均无 P95 画像 |
| 变体 | 实验 1=5；实验 2=6（完整模型+5 消融）；实验 3=6；实验 4 零训练 | 删除空消融 `no_profile`；`no_site` 同时关闭数值站点特征与提示站点背景 |
| 统计 | 保留 bootstrap 95% CI 与配对差；**本轮不输出 DM** | 用户决定；`dm_lag` 仅留记录 |

其余参数（d_model=64、4 头、2 层、dropout=0.1、patch 24/24、soft prompt 8、LoRA r=8 等）
沿用上一轮审定的工程取值与启发来源，不再在本轮改动。

### 5.3 阶段、步骤与进度口径

Goal Runner 状态文件 `.workbuddy/goal/state.json`（本地忽略，不进 Git）；
看板 `http://127.0.0.1:8770/` 每秒轮询；本轮 spec 见
`.workbuddy/goal/spec_formal_20261230.json`，旧状态备份为
`.workbuddy/goal/state_prev_20261230.json`。进度权重按预计分钟计。

| 阶段 | 内容 | 步数 | 权重（约分钟） |
|---|---|---:|---:|
| P0 | 计划冻结与配置/代码落盘 | 14 | 15 |
| P1 | 预检、数据核对与学习率定标 | 11 | 33 |
| P2 | 路线 A 特征提取与缓存校验 | 6 | 74.5 |
| P3 | seed 20261222 实验 1 | 5 | 14.5 |
| P4 | seed 20261222 实验 2 | 5 | 19.5 |
| P5 | seed 20261222 实验 3 | 10 | 260 |
| P6 | seed 20261222 实验 4 与交叉核对 | 6 | 6.5 |
| P7 | 证据整合与收敛判定 | 5 | 7.5 |
| P8 | 迭代复核（先建 R1，后续每轮 add-step 追加） | 7 | 13 |
| P9 | 定稿、验收与最终汇报 | 8 | 12.5 |
| P10 | 后续 seed 队列（空阶段，按需追加） | 0 | 0 |
| **合计** | | **77** | **456** |

实际时间与权重偏差大时，以 `goalctl.py log` 记录实际耗时并在下一轮修订权重口径。
看板每步使用 `goalctl.py set <id> active|done|failed --note ...` 更新；关键节点用
`goalctl.py log`；迭代轮次用 `goalctl.py round <n> --stage ...` 记录，`iteration.max=20`。

### 5.4 迭代复核协议（上限 20 轮）

每轮（R1–R20）至少完成以下动作，并各自对应一个可核对步骤：

1. **证据复核**：重算关键指标，核对日志、产物、配置、代码与数据口径的一致性；
2. **问题分析**：按“代码错误 / 配置口径 / 统计方法 / 泄漏风险 / 结果解释”分类；
3. **修改策略**：写明要改什么、影响哪些实验/变体、哪些不需要重跑；
4. **改写代码/配置**：修改后必须通过静态测试与 demo 验证；
5. **重跑受影响实验**：只重跑受影响范围；任何影响模型的修改后切换到新的
   `experiments.artifacts.root` 版本目录，禁止复用旧版本预测；
6. **再分析**：比较修改前后结果，更新结论与限制；
7. **收敛判定**：记录本轮结论；满足收敛条件则停止，否则用 `goalctl.py add-step`
   追加下一轮 R(n+1) 的步骤。达到 20 轮仍未收敛则暂停并报告未决项。

收敛条件：所有结果通过第 5.6 节清单；关键数字可独立复算；不存在未解决的实现/统计错误；
每个研究问题有明确回答（含效应量、区间、限制与替代解释），允许结论为负或不确定。

### 5.5 无人值守与断点续存

- **目标/进度**：复用已有 Goal Runner（`goalctl.py` + `board.py`），不另写代码；
  步骤状态必须对应磁盘/命令的真实结果，不把未验证步骤标 done。
- **提取续存**：`extract_feat.py` 异常时会落盘 `.partial<时间戳>.npz`，恢复时用
  `--resume-from` 跳过已完成哈希（已实现）。
- **变体级续存**：`runner.py` 在每个变体完成后立即通过 `ArtifactReuse.save` 落盘
  `tag_label_s{seed}_preds.parquet` 与 `_meta.json`；中断后以新的运行目录重启，
  `ArtifactReuse.find` 会在 `experiments.artifacts.root` 下的历史运行目录中按
  `tag + label + seed` 找到已完成变体并跳过，仅重跑当前中断的变体（最坏重跑一个
  变体：缓存类约 2.5 min，HF 变体最长约 62 min）。不另实现逐 epoch 检查点。
- **运行目录**：每次运行使用 `reports/runs/` 下新目录（`run_exp.py` 要求目录全新）；
  同一冻结版本恢复时保持 `artifacts.root` 不变以复用已完成变体；若改了影响模型的
  代码/配置，必须切换到新的版本根目录，避免旧版本预测被按 `tag+label+seed` 误复用。
- **外部中断**：看板只展示状态，不执行任务；断电/重启后由重新启动的运行命令继续，
  Goal Runner 的 `state.json` 需按磁盘实际结果回填，不假定上次进度仍在。
- **边界**：本轮不实现自动开机自启；中断后需人工重启会话/命令；未完成的种子与步骤
  在最终报告中如实记录。

### 5.6 最终验收清单

- 结果文件：seed 20261222 的 exp1–exp4 预测/元数据/计时/指标/汇总齐全，行数与口径可核对；
- 数值核对：主指标可由预测表复算；配对差与 bootstrap CI 输出可追溯；DM 已按要求不输出；
- 代码检查：`py_compile`、`run_demo.py`、`run_exp.py --check-plan`、`scripts/repo_check.py` 全部通过；
- 结论检查：研究问题逐条有结果、证据、限制；允许非预期结论，但不允许含糊或选择性汇报；
- 记录检查：每轮迭代有活动记录与步骤状态；未执行的 seed/步骤、失败尝试与未决问题均写入报告；
- 文档检查：实验计划表、研究计划与 README 与最终代码/配置一致，改动文件与行号清单齐全。

### 5.7 详细步骤清单（77 步，与 Goal Runner 规格同步）

| 步骤 | 阶段 | 权重(分钟) | 步骤内容 |
|---|---|---:|---|
| a01 | P0 | 1 | 核对并固化最终超参决定清单与来源（论文→官方项目→行业约定） |
| a02 | P0 | 1 | 修改 config：seed 顺序与 0.8B 本地模型路径 |
| a03 | P0 | 1 | 修改 config：extract backend/hf_model_path 与缓存路径占位 |
| a04 | P0 | 1 | 修改 config：提示模板、情景阈值字段与 max_text_tokens |
| a05 | P0 | 1 | 修改 config：温度尺度40、LoRA α=8、wd/warmup 字段 |
| a06 | P0 | 1 | 修改 experiments.py：删除 no_profile，no_site 同时关闭 prompt.use_site_context |
| a07 | P0 | 1 | 修改 models.py：no_llm dropout 与主模型对齐并核对参数量匹配 |
| a08 | P0 | 1 | 修改 encoders.py：移除 CrossVar 0.1 隐式残差混合 |
| a09 | P0 | 1 | 修改 trainer.py：3% 线性 warmup + constant 调度（QLoRA 配方） |
| a10 | P0 | 1 | 修改 metrics_eval/config：关闭 DM 输出，保留 bootstrap/配对差 |
| a11 | P0 | 2 | 计算训练段分位数（情景四阈值与分层 kt 三分位）并写回 config |
| a12 | P0 | 1 | 更新文档：实验2变体数6、删除profile、超参依据表与样本数口径 |
| a13 | P0 | 1 | 运行 py_compile、run_demo 与 run_exp --check-plan |
| a14 | P0 | 1 | 运行 scripts/repo_check.py 并记录改动清单 |
| b01 | P1 | 2 | 构建真实数据包，核对站数/窗口/样本数与1908 vs 1968口径 |
| b02 | P1 | 1 | 核对 train-only scaler、历史功率截点与 prompt 哈希无泄漏 |
| b03 | P1 | 1 | 核对建议提示文本 token≤128 并保存样张 |
| b04 | P1 | 3 | 用0.8B做3–5条 hf_local 提示试提取并记录耗时/显存 |
| b05 | P1 | 6 | 运行 cache 类 LR range test（ours_full，1e-6→1e-2） |
| b06 | P1 | 2 | 分析 range test 曲线并选定 cache 类 lr |
| b07 | P1 | 8 | 运行 frozen 软提示类 LR range test（route_hf_frozen） |
| b08 | P1 | 2 | 分析并选定 B 类 lr，记录依据 |
| b09 | P1 | 6 | 按 QLoRA 官方配方设 C 类 lr=2e-4并做短确认 |
| b10 | P1 | 1 | 固化 lr/wd/warmup/clip 配置并写回 config |
| b11 | P1 | 1 | 重跑 --check-plan 与配置校验，记录冻结指纹 |
| c01 | P2 | 69 | 启动0.8B全量特征提取（1,454个唯一提示，约69 min） |
| c02 | P2 | 1 | 监控提取进度与异常（每5–10%检查一次） |
| c03 | P2 | 1 | 提取完成后校验缓存哈希数、维度与无缺失 |
| c04 | P2 | 2 | 填入 cache_npz_path 并做缓存加载与 demo 冒烟 |
| c05 | P2 | 1 | 记录提取耗时/显存/sha256/文件位置 |
| c06 | P2 | 0.5 | 更新 Goal Runner 本阶段状态与日志 |
| d01 | P3 | 10 | 启动 exp1（5变体，新 run 目录） |
| d02 | P3 | 1 | 监控并核对5变体 preds/meta/timing/metrics 落盘 |
| d03 | P3 | 1 | 独立抽查预测行数与指标可复算 |
| d04 | P3 | 2 | 分析 exp1 主表（主指标/配对差/CI，不输出DM） |
| d05 | P3 | 0.5 | 记录 exp1 结论与异常 |
| e01 | P4 | 15 | 启动 exp2（完整模型+5消融=6变体） |
| e02 | P4 | 1 | 核对6变体落盘与 reused 状态 |
| e03 | P4 | 1 | 抽查 no_llm 参数匹配、no_site/shuffled_prompt 真实差异 |
| e04 | P4 | 2 | 分析 exp2 消融与 LLM 贡献（效应量/CI） |
| e05 | P4 | 0.5 | 记录 exp2 结论 |
| f01 | P5 | 2.5 | 启动 exp3 route_cache 缓存臂 |
| f02 | P5 | 2.5 | 启动 exp3 random_features_a 缓存对照 |
| f03 | P5 | 1 | 核对两个缓存臂落盘/timing/显存 |
| f04 | P5 | 62 | 启动并监控 route_hf_frozen（约62 min，断点可续） |
| f05 | P5 | 62 | 启动并监控 random_backbone_b（约62 min，断点可续） |
| f06 | P5 | 62 | 启动并监控 route_hf_lora（约62 min，断点可续） |
| f07 | P5 | 62 | 启动并监控 random_backbone_c（约62 min，断点可续） |
| f08 | P5 | 2 | 核对4个HF变体 preds/meta/timing/显存 |
| f09 | P5 | 3 | 汇总并分析 A/B/C 精度—效率与随机对照结论 |
| f10 | P5 | 1 | 记录 exp3 结论 |
| g01 | P6 | 1 | 运行/复用 exp1 预测做实验4（零训练） |
| g02 | P6 | 1 | 核对 exp4 lead_day/cs_stratum 输出与样本量 |
| g03 | P6 | 1 | 抽查分层阈值与指标复算 |
| g04 | P6 | 2 | 分析 NWP 条件分层结论 |
| g05 | P6 | 1 | 交叉核对 exp1–exp4 主表数字与文件一致 |
| g06 | P6 | 0.5 | 记录 exp4 结论 |
| h01 | P7 | 3 | 汇总 exp1–4 结果表与初步分析 |
| h02 | P7 | 2 | 按结果无误清单审计：泄漏/配置/代码/统计 |
| h03 | P7 | 1 | 形成问题清单与修订优先级 |
| h04 | P7 | 1 | 决定进入迭代R1或直接收敛并记录理由 |
| h05 | P7 | 0.5 | 记录阶段结论 |
| i01 | P8 | 2 | 迭代R1：重算关键指标并复核证据（日志/文件/配置） |
| i02 | P8 | 2 | 迭代R1：分析结果并提出修改策略或确认无需修改 |
| i03 | P8 | 2 | 迭代R1：按策略改写代码/配置（若需要）并跑测试 |
| i04 | P8 | 3 | 迭代R1：重跑受影响实验/变体（若需要） |
| i05 | P8 | 2 | 迭代R1：重新分析结果与结论变化 |
| i06 | P8 | 1 | 迭代R1：记录本轮结论并决定继续或收敛（iteration计数+1） |
| i07 | P8 | 1 | 迭代R1：核对 goalctl round/add-step 与看板显示 |
| j01 | P9 | 3 | 汇总最终指标表与显著性结果（注明单/多seed状态） |
| j02 | P9 | 2 | 更新中文报告/README：研究问题、结果、结论、局限 |
| j03 | P9 | 2 | 独立复核报告数字与 CSV/JSON 可追溯 |
| j04 | P9 | 1 | 运行收尾检查：repo_check、py_compile、run_demo、--check-plan |
| j05 | P9 | 2 | 检查结论清晰可论证（允许非预期结论）并列出未决问题 |
| j06 | P9 | 1 | 记录剩余 seed 队列状态与预计时长 |
| j07 | P9 | 1 | 更新 Goal Runner 状态并写活动日志 |
| j08 | P9 | 0.5 | 最终汇报改动/结果/日志路径 |

