# 实验方案与预计耗时表（2026-12-30）

## 1. 统一实验设置

- 数据：PVOD v5，10 站，按站时间顺序 70/10/20 切分，`embargo_steps=96`（1 天）；
  训练 1,908 个 7 天窗口，验证 264 个站点-日（约 42 窗口），测试 560 个站点-日（约 84 窗口）。
- 输入：7 天 15 min NWP（672 步）+ 站点/时间/几何特征；`ours_hist` 另加截点前 4 天历史功率。
- 训练：batch=8（239 步/epoch），epochs=30，patience=6，默认 **单 seed 20261222**；
  硬件 RTX 3070 Ti Laptop 8GB；模型档位 0.8B（本机）；4B 需 ≥16GB 显存另行冒烟。
- 指标：主指标 `nrmse_cap_pct`（白天点，对全部测试样本直接计算），辅以 RMSE_MW、
  MAE_MW、nMAE_cap、R²；bootstrap 95% CI（`n_boot=2000`，约 0.1 s，保留）；
  DM p 值。
- 共享前置：路线 A 离线提特征共 1,454 个唯一提示，约 **69 min**（只做一次，供所有缓存臂使用）。

## 2. 实验分组、变体与预计时间（单 seed，30 epoch 上限）

| 实验 | 变体 | 相对完整模型的改动 | 预计时间 |
|---|---|---|---:|
| **实验 1：深度基线对比**（5 臂） | PatchTST | 外部深度基线 | 1.85 min |
| | CrossVar（iTransformer 风格） | 外部深度基线 | 1.91 min |
| | Time-LLM 变体（原型重编程） | 外部深度基线 | 1.59 min |
| | `ours_nwp`（主模型） | 完整模型，NWP-only，缓存路线 A | 2.46 min |
| | `ours_hist`（扩展输入设置，单列） | 完整模型 + 截点前历史功率 | 约 2.46 min |
| | **小计** | | **约 10 min** |
| **实验 2：消融与 LLM 贡献分析**（7 臂） | `ours_full`（参考模型） | 完整模型（FiLM，cache，自适应提示） | 约 2.5 min |
| | `static_prompt` | 动态情景提示换为固定文本 | 约 2.5 min |
| | `no_site` | 去掉站点局地特征 | 约 2.5 min |
| | `no_profile` | 去掉训练期站点画像特征 | 约 2.5 min |
| | `no_llm` | 去掉 LLM 支路，换参数量匹配的 Transformer（差 6 参数） | 约 2.5 min |
| | `concat_fusion` | 局地注入由 FiLM 换为 concat | 约 2.5 min |
| | `shuffled_prompt` | 情景提示跨样本确定性打乱 | 约 2.5 min |
| | **小计** | | **约 17 min** |
| **实验 3：方案 A/B/C 精度—效率权衡**（6 臂） | `route_cache`（方案 A） | 离线 LLM 特征缓存 + 小下游网络 | 约 2.5 min |
| | `random_features_a`（A 随机对照） | 同维随机特征替代预训练嵌入 | 约 2.5 min |
| | `route_hf_frozen`（方案 B） | 冻结 0.8B 主干 + 软提示/投影端到端 | 62.1 min |
| | `route_hf_lora`（方案 C） | 方案 B + 原生 LoRA | 62.1 min |
| | `random_backbone_b`（B 随机对照） | 同结构随机初始化主干，走 B 路线 | 62.1 min |
| | `random_backbone_c`（C 随机对照） | 同结构随机初始化主干，走 C 路线 | 62.1 min |
| | **小计** | cache 类约 5 min + HF 类 4×62.1 min | **约 4.23 h** |
| **实验 4：NWP 条件分层评估** | 零训练，复用实验 1 已存预测（可跨进程磁盘复用） | 按 lead_day / NWP 晴空指数分层统计 | 秒级 |

**总预计时间**
- 30 epoch 满额上限：提特征 69 min + 实验 1–3 约 4.6 h + 加载/首次编译约 9 min
  ≈ **6.0 小时**。
- 若早停到约 10 epoch：训练部分约为 1/3，加提特征共约 **3 小时**。
- 实际预计 **3–6 小时**（单 seed；若改回 3 seed，训练部分约 ×3）。

## 3. 分组合理性检查

1. **实验 1（深度基线对比）**：只回答“相对基线是否有增益”；`ours_hist` 带历史功率，
   与纯 NWP 基线不同输入，因此表中单独标注、不与基线混排名。
2. **实验 2（消融与 LLM 贡献分析）**：全部是“完整模型（cache/FiLM）逐项去掉或替换一个因素”，
   共 7 个变体；`no_llm` 已做参数量对齐，`shuffled_prompt` 与 `static_prompt` 分别测
   “语义是否匹配”和“是否存在动态情景”；不再包含任何 HF 主干臂，分组干净。
3. **实验 3（方案 A/B/C 精度—效率权衡）**：A/B/C 三种路线与对应的随机对照（A 随机特征、
   B/C 随机初始化主干）放在同一组，独占所有 HF 主干训练；与其他实验无交叉变体。
4. **实验 4（分层评估）**：零训练，只消费已存预测；已补上可独立运行的磁盘复用（配置
   `experiments.artifacts.source_dirs` 指向实验 1 运行目录即可）。
5. **共享锚点说明**：`ours_nwp`（实验 1）、`ours_full`（实验 2）、`route_cache`（实验 3）
   实质是同一完整模型的跨实验参照；如配置 `artifacts.source_dirs` 可复用预测避免重复训，
   独立运行时每份仅约 2.5 min，对总时间影响很小。

## 4. 正式实验以外事项完成情况

- 代码重构与复核：`py_compile`、lint 0 issues、`run_exp.py --check-plan`、`run_demo.py` 10/10、
  `run_exp.py --demo` 全部实验通过；实验 4 独立磁盘复用已实测通过。
- 新增加固：`shuffled_prompt`（`PromptControl`）、路线 A 随机特征对照
  （`cache_random_init`）、NoLLM 参数匹配（`TransformerParamMatcher`，1024 维缓存差 6 参数）、
  单 seed 配置、bootstrap 可关闭守卫（默认仍 2000）、`film_fusion` 重复臂移除。
- 未做/受限：现代基线（Chronos-2/UniCA/PARA-PV 等）因无公开可执行代码/权重未接入，
  仅记录在 `review_notes_cn.md`；4B 在本机 8GB 的 NF4 训练未跑通（按规则跳过）；
  路线 A 全量特征提取与正式训练尚未启动。
