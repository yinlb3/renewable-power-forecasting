# LLM 短期光伏子项目核查与扩展实验报告（2026-12-30）

> 本文件记录对 `research_plan_cn.md` / `results_cn.md` 与 `reports/runs/` 的独立核查、修复、新增对照实验及未来实验建议。
> 所有新增实验产物在 `reports/extensions/`，脚本在 `reports/audit/`；不覆盖 `reports/runs/` 冻结正式结果。
> 本机环境：RTX 4080 SUPER 16GB，`ml` conda（Python 3.13.18 / torch 2.15.0+cu134）。

## 1. 结果可复算性与一致性核查

- 对 5 个 seed × 17 个模型 = 85 个 `*_preds.parquet` 独立复算 `nrmse_cap_pct = 100*sqrt(mean(((y-yhat)/cap_mw)^2))`：
  - 85/85 行复算成功，与 `all_seeds_metrics_overall.csv` 最大绝对差 **0.0**；
  - 每个模型每个 seed 预测行数 29,090、唯一 `(station,day,slot)` 键 29,090、预测值全部有限；
  - `all_seeds_contrasts.csv` 的显著 seed 数与 `results_cn.md` 表格一致（如 exp1 5/5、exp2 static 0/5、no_llm 5/5、concat 4/5 等）。
- **非完全确定性**：同 seed 同配置的 `ours_nwp`（exp1）、`ours_full`（exp2）、`route_cache`（exp3）预测并非逐点相同（最大绝对差 0.15–4.41 MW，nRMSE 差 ≤0.02 pp），原因是未开启 cudnn/算法确定性；不影响均值结论，但复现时不应期待 bitwise 一致。
- 参数匹配声明核对：`ours_full`=276,289 参数，`no_llm`=276,279（差 10，一致）；`route_hf_frozen`/`random_backbone_b` trainable 292,673，`route_hf_lora`/`random_backbone_c` trainable 2,012,993（一致）；`ours_hist` 288,577；`patchtst` 1,332,576、`cross_var` 917,856、`time_llm` 1,300,256、`concat_fusion` 276,673、`no_site` 276,289。

## 2. 文档/配置与实现不一致（已修）

1. **学习率记录不一致**：`config.yaml` 写 `learning_rate: 0.0003`，`config.local.yaml` 覆盖为 `0.0005`；文档称正式结果用 5e-4。旧 `meta.json` 未落盘学习率，事后无法从产物直接核验。已改 `src/trainer.py`，后续训练 meta 记录 `learning_rate / weight_decay / batch_size / configured_epochs / configured_patience`。
2. **LoRA 2e-4 无实现**：计划/结果文档称“LoRA 变体由本地运行器覆盖为 0.0002”，但 `src/` 与 `run_exp.py` 中**没有任何 2e-4 覆盖逻辑**。旧 exp3 的 LoRA 实际与其余模型同用 5e-4。文档已更正；若未来坚持 LoRA 用 2e-4，需显式实现并按统一超参协议重跑。
3. **cache 路径相对 CWD 解析**：`runner.py` 仅对 `cache_npz_path` 未用 `resolve_path`，从非仓库根目录运行会找不到缓存。已修为按仓库根解析。
4. **旧 exp1 深度基线缺少站点特征（公平性缺陷）**：`ours` 接收 8 维站点特征且 `no_site` 消融显示 +0.80 pp 贡献，而 `patchtst/cross_var/time_llm` 实现仅吃 18 维数值序列、完全拿不到站点向量与提示分支。旧 exp1 的 2.3–3.4 pp 优势被该混淆放大。已给三类深度基线加入同源站点投影（`src/baselines_nn.py`，`Linear(site_dim,d)` 加到编码器输出 token 上），并 5 seed 重跑（见 §4）。
5. 新增配置项（向后兼容，默认关闭）：`model.cache_norm`（none/center/l2/center_l2/whiten）、`prompt.kind: rich`（逐日昼间情景模板，`config_rich.yaml` 单独实验用）。README 中“非深度模型不参与对比”与本次新增传统基线冲突，已在文档注明传统基线单列为 §4.2，不混入 exp1 原表。

## 3. 数据构造、泄露与提示词核查

### 3.1 切分与窗口
- 每站按时间 70/10/20 切分、两侧各 1 天 embargo；实测各站 train 最后一天与 val 首日间隔 2 天，val→test 同样 2 天；train/val/test 的 `(station, day)` 交集为 0。
- 标准缩放 `FeatureScaler` 只在训练窗口上拟合；`ours_hist` 历史功率严格取 `step < start_day*96 - 64`（截点前 16 h），无未来功率。
- **风险 1：训练窗口大量重叠**：`window_stride_days=1`、`window_days=7`，1908 个训练窗口 ×7 = 13,356 个站日槽位，仅覆盖 1,968 个唯一站日（重复约 6.8×）；相邻窗口共享 6/7 天。不会泄露到验证/测试（val/test 用不重叠块），但有效样本独立性和早停/epoch 语义受影响。
- **风险 2：按站切分导致跨站日历重叠**：`station05` 只有 101 天有效日，其训练期为 2019-03-05～2019-05-12，覆盖其他站 test 期（最早 2019-04-06 起）的数周；`station03` 训练期也到 2019-04-27。跨站输入独立，但同期天气/季节型模式可经 station05 进入训练。另测试集各站日历窗口不一致（最早 04-06，最晚 05-25），聚合指标混合季节。
- **窗口构造核对**：test 84 窗口 = 560 站日（84×7=588，尾块 28 个补齐日 mask=0 不计分）；val 42 窗口 = 264 站日（30 个补齐槽位）。测试/验证窗口互不重叠、无补齐日重复计分。
- **敏感性实验**：见 §5（global_calendar 切分、stride 3/7 去重叠）。

### 3.2 提示词多样性（旧版）
- 2,034 个窗口仅 1,454 条唯一文本（重复率 28.5%），`val` 与 `train` 文本重复 2/42、`test` 与 `train` 重复 3/84。
- **模板完全固定**：把数字掩码后只有 **4 种**文本形式（4 个情景短语），全窗仅 3 个连续统计量+1 个短语变化；唯一 prompt 的字符二元组 Jaccard 相似度均值 **0.704**（中位 0.663，P90 0.829），长度 174–176 字符。
- **token 截断**：`max_text_tokens=128`，Qwen3.5-2B tokenizer 下旧提示 127–129 token（均值 128.5），1,227/1,454 唯一提示 >128 token（全量窗口更多），统一截断丢失结尾；所有路线一致但属设计缺陷。
- **统计口径错误**：`regime_stats` 对 7 天全部 672 步（含夜间 cosz≤0、GHI≈0 的步）求均值/方差，`rad_level` 实际被夜长稀释约一半（大量 0.03–0.10），阈值 `0.1937/0.2527` 也随之绑定季节/日长而非天气；`var_ratio`/`ramp_ratio` 同样被夜间零值稀释。
- **缓存嵌入几何坍缩**：1,454×2048 的 Qwen3.5-2B mean-pool 缓存向量两两余弦均值 **0.9988**（std 0.0007，最小 0.9976），有效秩仅 **4.49**，第一主成分解释 50.4% 方差，与均值向量余弦 0.9994。路线 A 的“情景条件”在表示空间几乎退化为常向量；随机特征对照 `random_features_a`（各向同性随机单位向量）反而 12.67% 优于预训练缓存 13.42%，与这一几何坍缩一致。
- **新版 rich 提示**（逐日昼间统计 7 天 + 具体短语，`config_rich.yaml`，max tokens 512）：2,034 条全部唯一，数字掩码后 594 种，平均 414 token；但嵌入两两余弦仍 **0.9938**、有效秩 8.09，仍强各向异性；字符 Jaccard 0.724（因共享固定句式）。仅提升表面多样性，未自动解决表示坍缩。

## 4. 新增对照实验结果（5 seed，同一测试集 29,090 点）

### 4.1 公平深度基线（站点特征补齐，`reports/extensions/exp1_fair_site/`）

| 模型 | 旧 exp1 nRMSE (%) | 公平版 nRMSE (%) | 公平版相对 ours_nwp 配对差 (pp) | 显著 seed 数 |
|---|---:|---:|---:|---:|
| `ours_nwp` | 13.42±0.78 | **13.41±0.80** | — | — |
| `time_llm` | 15.75±0.80 | 13.88±0.76 | +0.47±0.81 | 3/5 |
| `ours_hist` | 13.99±0.34 | 13.97±0.34 | +0.57±1.08 | 4/5 |
| `patchtst` | 15.87±0.81 | 14.89±0.80 | +1.50±0.57 | 5/5 |
| `cross_var` | 16.76±0.44 | 15.11±0.40 | +1.71±1.01 | 4/5 |

结论修正：旧“5/5 seed 显著优于全部深度基线、增益 2.34–3.35 pp”在补齐站点输入后不成立。`time_llm` 提升 1.87 pp 后与主模型差距缩至 0.47 pp 且仅 3/5 seed 显著；对 PatchTST/CrossVar 的优势也降至 1.5–1.7 pp。

### 4.2 传统非 LLM 基线（同切分/同输入特征，`reports/extensions/traditional_baselines/`）
特征：18 维标准化数值序列 + 8 维站点 + 10 维站 one-hot + 时段 sin/cos，共 38 维；按白天点回归单位化功率；训练 549,420 行；仅用训练集。

| 模型 | nRMSE (%) 5 seed | MAE (MW) | R² |
|---|---:|---:|---:|
| `tab_lgbm`（LightGBM 400 树，lr .08，63 叶） | **12.45±0.12** | 1.568 | 0.821 |
| `tab_ridge`（numpy 闭式解，α=1） | 14.04±0.00 | 1.908 | 0.768 |
| `tab_climatology`（训练期站-时段均值） | 20.57±0.00 | 2.962 | 0.543 |
| `tab_persistence`（截点前同槽位最后观测） | 23.74±0.00 | 2.893 | 0.342 |

**关键修正**：传统 LightGBM 比主模型 `ours_nwp`（13.42%）低约 0.97 pp，且跨 seed 稳定（std 0.12）。主模型“优于深度基线”的结论不能外推为“优于传统强基线”；论文必须把该基线纳入主表或明确限定比较范围。说明：本环境 `sklearn.linear_model.Ridge.fit` 会挂起（疑似本机 sklearn/OpenMP 兼容问题），故 Ridge 用等价 numpy 正规方程实现。

### 4.3 路线 A 嵌入几何修正与提示版本（`reports/extensions/cache_norm_prompt/`）

| 变体 | nRMSE (%) | 相对 cache_orig 差 (pp) | 显著 seed 数 |
|---|---:|---:|---:|
| `cache_center_l2` | **12.39±0.20** | −1.00±0.78 | 4/5 |
| `cache_center` | 12.47±0.18 | −0.92±0.86 | 4/5 |
| `cache_l2` | 12.50±0.26 | −0.89±0.80 | 4/5 |
| `hpo_lr1e4_drop0.1`（仅调 lr/dropout） | 13.09±0.44 | −0.30±1.13 | 4/5 |
| `cache_orig` | 13.39±0.77 | — | — |
| `rich_none`（新版逐日 prompt，未归一化） | 13.53±0.66 | +0.14±0.30 | 1/5 |
| `rich_whiten` | 13.63±0.25 | +0.25±0.96 | 4/5 |
| `cache_whiten` | 13.95±0.27 | +0.57±0.61 | 2/5 |
| `hpo_lr1e4_drop0.1_whiten` | 14.92±0.22 | +1.54±0.88 | 5/5 |

- 去均值+L2 归一化（center_l2）把路线 A 从 13.39 降到 **12.39±0.20**，跨 seed 方差大幅缩小，达到与 HF LoRA（12.29）和传统 LGBM（12.45）同一水平；说明预训练嵌入不是无用，而是原 mean-pool 向量各向异性导致投影层几乎只看到常数偏置。
- **仅改提示词不够**：rich 逐日提示（更大信息量、2048 条全唯一）单独使用 13.53，无增益（+0.14 pp，1/5 显著）；嵌入仍高度各向异性（cos .9938）。
- **超参交互**：HPO 选出的低学习率 1e-4 与 whiten 组合会崩到 14.92；中心化/L2 与 LR/dropout 存在强交互，调参必须在目标特征几何下做。

### 4.4 超参调优（验证集网格，`reports/audit/hpo_stage1_lr_dropout.json`）
仅用 42 个验证窗口（264 站日）的 nRMSE 选参，3 seed 平均：
| LR | dropout 0.0 | dropout 0.1 |
|---|---:|---:|
| 1e-4 | 13.31±0.18 | **11.91±0.54** |
| 3e-4 | 13.29±0.34 | 12.43±1.02 |
| 5e-4（原有效配置） | 13.50±0.16 | 12.58±0.83 |
| 1e-3 | 13.51±0.11 | 13.46±0.14 |
- 选定 lr=1e-4、dropout=0.1；在测试集上仅带来 13.39→13.09（−0.30 pp，4/5 显著），仍差于 center_l2（12.39）与 LGBM（12.45）。
- 结论：原冻结配置并非验证最优；但 val 仅 42 窗、噪声大，单轮 HPO 收益有限且与特征归一化强交互。**尚未**用统一调优配置全量重跑 exp1–3 的 HF 路线（预计 5 seed ≥3 h），该统一重跑列为下一步必做。

### 4.5 切分/窗口构造敏感性（`reports/extensions/split_sensitivity/`）
同一缓存/超参，仅改切分或训练窗口步长（5 seed 均值）：

| 变体 | nRMSE (%) | 相对 per_station 差 (pp) | 显著 seed 数 |
|---|---:|---:|---:|
| `per_station`（原协议，stride=1） | 14.60±0.67 | — | — |
| `stride3`（训练窗步长 3 天） | 14.72±0.33 | +0.12±0.91 | 4/5 |
| `stride7`（训练窗不重叠） | 15.05±0.20 | +0.45±0.75 | 3/5 |
| `global_calendar`（全站统一日历切分） | 15.25±0.40 | +0.65±0.63 | 3/5 |

- 说明 1：本套件 `per_station` 绝对值为 14.60（旧 `route_cache` 13.42），原因是重新提取的共享缓存向量与旧缓存存在 BF16 批次数值差（共享 1,454 条向量平均绝对差 3.4e-4、最大 0.25），在原始未归一化嵌入+高 LR 下足以使训练轨迹漂移（同 seed 的 val loss 差 1e-4 级、test nRMSE 可漂移 1 pp 级）。这本身说明路线 A 原始特征数值敏感/不稳定；归一化后（§4.3 center_l2）方差明显降低。
- 说明 2：`global_calendar` 使全站测试期统一为 2019-04-06～06-13，但 station05 训练日变为 0（其数据始于 2019-03-05）、station03 仅 47 天，因此 +0.65 pp 不能全部归因于“消除跨站日历重叠”，同时包含训练样本减少与对 station05 零样本外推。方向仍提醒原按站切分在测试期与 station05 训练期重叠上偏乐观，应在论文中并列报告两种切分或明确限制。
- 说明 3：stride7 去重叠后略差（+0.45 pp），说明相邻窗口重叠起到数据增广/正则作用，不构成测试泄露（val/test 本来不重叠）；但报告“1908 个训练窗口”时应注明仅 1,968 个唯一站日、重复约 6.8×（有效独立样本少于窗口数）。

## 5. 每条既有结论的证据评估与补强

| 原结论 | 核查判断 | 需要补充/修正 |
|---|---|---|
| 1. LLM+NWP 框架 5/5 显著优于深度基线，增益 2.3–3.4 pp | **夸大**：基线缺站点特征；补齐后时域基线 Time-LLM 仅 0.47 pp 且 3/5 显著；传统 LGBM 12.45 直接优于主模型 13.42 | 主表加入公平深度基线+传统基线；多主对比做 Holm 校正；跨 seed 汇总预测后再做一次日块 bootstrap |
| 2. 预训练 LLM 主干不是增益主因 | **成立且更强**：随机主干 12.32/12.42 与预训练 frozen/LoRA 12.76/12.29 持平；缓存嵌入各向异性（cos .9988, rank 4.5）解释路线 A 随机特征反超 | 增加线性探针（嵌入预测 rad/var 的 R²）判断嵌入是否含可读信息；报告预训练/随机主干配对 CI 而非仅均值 |
| 3. 路线 A 预训练嵌入收益跨 seed 不稳定 | **成立，但根因可修**：center_l2 后 12.39±0.20，显著优于原 cache 与随机特征均值 | 把 center/L2 作为路线 A 默认预处理；与 random_features 做同 seed 配对检验；报告提取批次数值差异 |
| 4. LLM 支路/提示语义有贡献，动态模板无增益 | **部分成立但解释弱**：static≈full (+0.01)，shuffled +0.59；旧提示 4 模板/相似度 0.70/夜间稀释/截断；rich 提示单独无增益 | 修正昼间统计与 token 长度；把“提示语义”与“嵌入几何”解耦（固定文本+不同嵌入归一化）；做提示消融（去站点句/仅数字/仅文本） |
| 5. 站点特征重要，concat 略优 FiLM | **成立**（no_site +0.80、concat −0.82），但公平基线也吃站点后差距收窄；调参后可能变化 | 统一超参后重跑 exp2；站点特征分组消融（经纬度/容量/倾角/配比） |
| 6. 全 lead_day/晴空指数层领先 | 分层基于旧基线（缺站点），需用公平基线重算；自身相对优势可能缩水 | 用公平基线重算 exp4 分层；补按季节/站点/缺测比例分层 |
| 7. 主指标可由 preds 0 误差复算 | **成立** | 保持；补充逐 seed 汇总预测的 CI |

## 6. 未来实验设计（按优先级，文献筛选基于本地 catalog 篇关摘与既有笔记）

文献利用方式：先读 `literature/catalog/enriched_catalog.json` 92 条的题名/摘要与 `reading_notes/skim-*.md` 摘要级条目，按关键词（LLM/prompt/超参/基线/协变量/泄漏）筛选，未对粗读 PDF 做全文渲染；仅主文献笔记与关键条目摘要进入上下文。

1. **统计与基线规范化（最高优先）**
   - 把 `tab_lgbm`、Ridge、气候态/持续性、公平 `patchtst/time_llm/cross_var` 纳入主表；补现代 TSFM 基线：Chronos-2（协变量 ICL，F3）、CoRA（零初始化条件注入，F4）、UniCA（F5）、LightGTS-Cov（轻量协变量残差，F7）、PARA-PV（冻结基础模型+检索，F8）、VOLT（电力专用 TSFM，F1）。相关文献提醒：Tan et al. 2023（NeurIPS，LLM 对时序并非必要）与 Williams et al. 2024（ICML，Context is Key）支持当前负向发现的写作方式，但要求强基线不可缺。
   - 参考 Bergmeir et al. 2018：纯自回归可用 K-fold，但本任务输入是 NWP 外部协变量、非纯自回归，禁止随机 K-fold；用时间序列滚动/嵌套验证。
2. **统一超参重跑（必做）**
   - 在 center_l2/center 几何下重新做 HPO（目标：lr、dropout、d_model、patch、wd、batch，随机搜索参考 Bergstra & Bengio 2012），选一份超参；随后 exp1–exp4 全部变体（含 HF frozen/LoRA/random backbone，约 3–4 h）用同一份超参重跑 5 seed；禁止逐模型单独调参造成二次混淆。
   - 每个模型 meta 必须落盘完整生效配置（已实现 lr/wd/batch/epochs/patience，建议加 config hash）。
3. **数据与提示词**
   - 主协议改用 `split.mode=global_calendar`（或至少双协议并列）避免 station05 跨站日历重叠；训练窗口 stride=7 去重叠，或权重 1/重叠次数；报告有效独立样本数。
   - 提示词：昼间统计修复、去掉 128 token 截断（rich 需 512 或压缩模板到 ≤128）、逐日情景保留连续变量（不要只 4 个短语）；用 distinct-n、模板数、嵌入有效秩/余弦、线性探针共同评估多样性，而非只看文本唯一数。
    - 检验 PVOD `nwp_*` 是否为发布时点已知预报（若为再分析/事后融合需降级声明）；补 leave-one-station-out 零样本测试。
4. **机制与效率**
   - 路线 A：center_l2 + 线性探针 + 与随机特征同 seed 配对；检验嵌入维度投影（PCA 64/128）与是否真正编码情景。
   - 路线 B/C：预算内对比冻结/软提示/LoRA/随机主干同参数量；报告能耗、显存、时延和精度-效率 Pareto；当前 LoRA 代价 ~11.3 GB、~428 s，较 cache 无数量级优势。
   - 传统强基线+LGBM 残差/混合（LLM 条件仅作残差校正）可能是更现实落点。
5. **统计口径**
   - 5 个训练 seed 共享同一测试集，不是 5 个独立测试重复；主推断应以“5 seed 平均预测 + 按日块 bootstrap（day-block）”为主，或分层 bootstrap 同时重采样 seed 与 day；避免把“5/5 seed 显著”当作 5 次独立验证；对多组消融做 Holm/BH 校正；效应量小（<0.2 pp）的结论不得作为正面卖点。

## 7. 复现命令
- 可复算核查：`python projects/llm_short_term_pv/reports/audit/audit_results.py`
- 提示/数据核查：`python projects/llm_short_term_pv/reports/audit/audit_data_prompts.py`
- 传统基线：`python projects/llm_short_term_pv/reports/audit/tab_baselines.py`
- 扩展套件：`python projects/llm_short_term_pv/reports/audit/run_extensions.py --suite {exp1,cache_prompt,split}`
- 配对汇总：`python projects/llm_short_term_pv/reports/audit/summarize_ext.py <suite> <base>`

## 8. 2026-12-31 附录：V2 修复与复现核查

- **缺陷 4（ArtifactReuse 无指纹）**：`src/artifacts.py` 增加 `config_fingerprint`（data/protocol/split/strategy/features/target/site/prompt/model/training，去 seed 相关项）与 `data_fingerprint`（测试键/y/cap + 划分样本数）；`find` 要求 `config_fp` 匹配，旧无指纹产物一律不复用；`save` 写入两个指纹。验证：同指纹复用、异指纹拒绝、旧 meta 拒绝（stage2 `reuse_fingerprint` PASS；runner demo 全通过）。
- **缺陷 5（external_runs 历史功率静默全零）**：`bundle._ext_ds` 原对 `include_history_power` 拼接零矩阵；现由 `config.validate_config` 直接拒绝 `external_runs` + `include_history_power=True`（报错而非静默）。验证：`external_hist_rejected` PASS。
- **缺陷 6（random_features_a 固定 cfg seed）**：`run_seed` 由 runner 传入 registry→NwpLlmForecaster→build_text_encoder→CachedTextBackbone，随机 bank 随运行 seed 变化；同 seed 相同、异 seed 不同（`random_bank_seed` PASS）。
- **缺陷 7（LoRA 2e-4 文档不符）**：`research_plan_cn`/`results_cn`/`config.local.yaml` 注释统一说明：代码无 LoRA 2e-4 覆写，冻结期全部路线用 5e-4；v2 统一超参由 HPO 选定（lr=1e-4）。同时修正 `config.yaml`（3e-4）与 `config.local.yaml`（5e-4）覆盖关系的说明。
- **复现性（实测）**：同 seed 20261222 新跑一次 exp1 比对——`patchtst`/`cross_var`/`time_llm` 与主 run 逐点完全一致（差 0）；`ours_nwp`/`ours_hist` 存在最大 0.13 MW 逐点差（nRMSE 12.2478 vs 12.2452，差 0.003 pp）。排查到训练态 CUDA dropout mask/RNG 在重复调用间不固定（同一模型重复前向逐层分叉、mask 计数不同），幅度远小于结论效应（1.5–2.7 pp），**不影响结论**；按用户决定不做第二次复跑比对（c02 skipped、exp1 不重跑）。`set_seed` 开启 `cudnn.deterministic=True`、`benchmark=False`、`use_deterministic_algorithms(True, warn_only=True)`；同 seed 两次运行在 smoke 与正式 seed1 上逐点一致（exp1/exp2 nRMSE 完全复现）。
- **新发现（非缺陷）**：`run_v2` 新建 run 目录时 `exp4` 在 `reuse=false` 下无输入，已为 `ExperimentRunner` 增加同目录产物读取回退；`run_v2 --resume` 支持同目录复用；v2 产物文件名为 `exp{k}_timing_s{seed}.csv`/`exp{k}_metrics_overall_s{seed}.csv`，`board.py` 矩阵扫描已兼容。
- **验证结果**：`stage2_check.py` 17/17 PASS（`reports/audit/stage2_check.json`）；`verify_v2_run.py` 对 `v2_main_s20261222` 17/17 PASS（29090 行、独立 nRMSE 差 0、指纹齐全）；`prompt_diversity.py` 输出 `reports/extensions/prompt_diversity/prompt_diversity.json`（per_station 1454 唯一文本/4 模板/余弦 0.9988/有效秩 4.49；gc 1362/4/0.9988/4.51；rich 2034/594/0.9954/8.56）。
