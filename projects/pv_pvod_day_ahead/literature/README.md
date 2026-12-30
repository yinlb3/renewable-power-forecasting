# PVOD 参考资料索引

更新：2026-12-30（含文末跨方向共享文献归档说明）。

**本地目录纪律与入库边界**：

- `projects/pv_pvod_day_ahead/literature/papers/` 是**本地论文 PDF 目录**：本地只放 PDF，平铺、不按主题
  建子目录；**PDF 因出版商版权原因一律不入 Git**（`.gitignore` 全局
  忽略 `*.pdf`，已从 Git 索引移除但本地磁盘文件完整保留）。
- `projects/pv_pvod_day_ahead/literature/text/` 是**本地抽取全文文本目录**（同名 `.txt`）：全文文本同样
  只留本地、**不入 Git**。阅读优先对 `.txt` 用 `paper_reader.py` 的
  `outline` / `find` 分层查段，或用模块化拆解工具 `paper_digest.py`
  生成实验维度证据包（默认缓存在本地 `cache/paper_digests/`，同样忽略不入
  Git）。两者读 `.txt` 均只用标准库零额外依赖；从 PDF 新抽文本时
  `paper_reader.py` 优先用 `pypdf`，未装时自动回退到已预装的
  `pymupdf`（PyMuPDF），均不自动安装包。
- **入库的内容**（不含出版商全文）：总索引 `projects/pv_pvod_day_ahead/literature/index.json`（只含页数、
  字数、标题候选与检索词频等元数据）、更名与检索记录 `projects/pv_pvod_day_ahead/literature/catalog/`、
  阅读摘抄与原文必要短段引用 `projects/pv_pvod_day_ahead/literature/reading_notes/`、以及本文件。
- 论文信息分三层：计划与筛选结论写入 `projects/pv_pvod_day_ahead/method_controls/screening_notes.md`；
  复现需要的细节摘抄放 `projects/pv_pvod_day_ahead/literature/reading_notes/`；原文 PDF 放 `projects/pv_pvod_day_ahead/literature/papers/`。
  `projects/pv_pvod_day_ahead/literature/text/` 是本地全文检索文本缓存（不入 Git），`projects/pv_pvod_day_ahead/literature/index.json` 是已入库的元数据索引（不含正文句子）。
- `projects/pv_pvod_day_ahead/literature/supplementary/` 是本地补充材料目录：下载的补充材料 PDF 和
  未下完的 `.part` 残片均不入 Git（`.part` 也不作为正式引用依据）。
- 文件命名：`<第一作者姓 首字母> et al - <年份> - <标题下划线>.pdf`。

## 核心文献与哈希核验（本地 PDF 核验用）

由于 PDF 不入 Git，换机器后重新收齐 PDF 放进本地 `projects/pv_pvod_day_ahead/literature/papers/` 时，
可用下表完整 sha256 核对是否与原文件完全一致（2026-12-22 实测计算）。

| 文件名 | DOI / 说明 | 完整 sha256 |
|---|---|---|
| `Yao T et al - 2021 - A_photovoltaic_power_output_dataset_Multi-source_photovoltaic_power_output_dataset_with_Python_toolkit.pdf` | PVOD 原文，*Solar Energy* 230 (2021) 122–130；DOI `10.1016/j.solener.2021.09.050` | `30bc689e697bf2b7df7f9c254b386d02ecfa9ff3515241f4ffa31acc7b79ca35` |
| `Zhang Y et al - 2026 - Rethinking_the_use_of_deep_learning_methods_for_photovoltaic_power_forecasting.pdf` | 2026 后续论文，*Nature Communications*；DOI `10.1038/s41467-026-73817-3` | `4de2f2ccb5c356c6238e8107cbcb469eba9578ccf39da1995591774622c6cfe4` |
| `Asghar R et al - 2024 - Artificial_Neural_Networks_for_Photovoltaic_Power_Forecasting_A_Review_of_Five_Promising_Models.pdf` | ANN 光伏综述（2024） | `13cac311e937d1b88bd6bc3febedd28be9167b384adfd281c3b9ebcac643b3b7` |
| `Khouili O et al - 2025 - Evaluating_the_impact_of_deep_learning_approaches_on_solar_and_photovoltaic_power_forecasting_A_systematic_review.pdf` | 深度学习光伏/太阳能系统综述（2025） | `1b20c66429224431b65a13d5b0de4838379c877c2c0b6d6186b3a217f76ab994` |

已入库的阅读笔记：

- `projects/pv_pvod_day_ahead/literature/reading_notes/zhang-2026-cross-unet.md`：含官方完整补充材料
  Note 2 的 NWP lead 窗口（+28 至 +54 h，每日运行一次 WRF、ECMWF 12 UTC
  初始化）正式核实结果。早期基于未下完 `.part` 的短摘文件与作废 `.part`
  残片均已清理移除，不再引用。
- `projects/pv_pvod_day_ahead/literature/reading_notes/asghar-2024-ann-review.md`：Asghar 2024 综述阅读笔记。
- `projects/pv_pvod_day_ahead/literature/reading_notes/khouili-2025-dl-review.md`：Khouili 2025 综述阅读笔记
  （其参考文献 [17][18] 提供了 Larson 2016 与 Zhang 2019 AnEn 的经典线索，
  DOI 已经 Crossref 核准，见 `projects/pv_pvod_day_ahead/literature/pv_forecasting_reviews_2024_2026_cn.md`）。

## 其余本地归档论文（同一命名规则）

- 通用时序/架构方法对照（非领域基线）的 arXiv/会议 PDF（文本在本地
  `projects/pv_pvod_day_ahead/literature/text/`）：`Nie Y et al - 2023`（PatchTST）、`Wu H et al - 2023`
  （TimesNet）、`Wang S et al - 2024`（TimeMixer）、`Liu Y et al - 2024`
  （iTransformer）、`Zeng A et al - 2023`（DLinear/LTSF-Linear）、
  `Lim B et al - 2021`（TFT）、`Vaswani A et al - 2017`（Transformer）。
  以上文件在本地 `projects/pv_pvod_day_ahead/literature/papers/` 均有完整 PDF，其页数与标题索引见
  已入库的 `projects/pv_pvod_day_ahead/literature/index.json`。
- 已下载并读全文的 4 篇 PVOD 施引领域论文：`Tao K et al - 2024`
  （PTFNet，*Applied Energy*）、`Yang J et al - 2024`（STLAN，*IEEE TSTE*）、
  `Liu M et al - 2025`（CDG，*Energy and Buildings*）、`Ouyang Z et al - 2025`
  （MSTFCN，*Energy Informatics*，开放获取）。全文阅读结论与决策见
  `projects/pv_pvod_day_ahead/method_controls/screening_notes.md` 与 `projects/pv_pvod_day_ahead/report_cn.md`
  第 4.1、4.2 节。
- 原 `energyinformatics2025_pvod.pdf` 与 Ouyang 2025 是同一 PDF
  （sha256 相同），重复副本已归入本地历史归档（不入 Git），活动文献
  目录只保留统一命名的一份。

## 作者代码、McClear 输入与参考图

- `projects/pv_pvod_day_ahead/local_src/PVODataset_repo/`（只留本地、Git 忽略、不随仓库分发）：作者 GitHub
  仓库 `yaotc/PVODataset` 的本地副本（commit `c74e41c`），上游 MIT
  LICENSE 保留在该目录内。仅 `src/utils.py` 做了 `np.NaN -> np.nan`
  兼容别名修改，作者算法未改；`src/Demo_Kpv.py`、`src/demo_K_pv.ipynb`、
  `src/SampleCode.ipynb` 均为作者原件。
- McClear 晴空输入（`projects/pv_pvod_day_ahead/local_src/PVODataset_repo/datasets/McClear/` 下的
  `s7_clr_data_17-19.csv`、`s7_clr_data.csv`、`s7_clr_data_6-7.csv`）：
  来自 SoDa 网站的 CAMS McClear 服务（Yao et al. 2021 第 126 页脚注 4，
  `http://www.soda-pro.com/web-services/radiation/cams-mcclear`），是作者
  下载的固定晴空输出、不在 PVOD v5 zip 内。这 3 个小 CSV 只留本地、
  不入 Git（整个 `projects/pv_pvod_day_ahead/local_src/PVODataset_repo/` 目录均被忽略）。本地从原工作
  目录拷入即可运行作者案例。详细说明见 `projects/pv_pvod_day_ahead/author_case/README.md`。
- `projects/pv_pvod_day_ahead/literature/author_notebook_figs/`（已入库）：从作者 notebook 导出的原始输出图
  （`SampleCode` 与 `demo_K_pv` 图），用于对照官方图面结果，版权归原作。

## 新增文献与阅读规则

- 新下载的 PDF 只放本地 `projects/pv_pvod_day_ahead/literature/papers/`（平铺、PDF-only），不要放进 Git；
  用 `python -X utf8 scripts/paper_reader.py index projects/pv_pvod_day_ahead/literature/papers`
  （需要环境中有 `pypdf`）生成/更新本地 `projects/pv_pvod_day_ahead/literature/text/` 与 `projects/pv_pvod_day_ahead/literature/index.json`；
  `index.json` 不含正文句子，可随文献元数据一起提交，提交前核对
  `git status` 确认没有把 PDF 或 txt 加进去。
- PVOD 数据下载来源、版本、sha256 与许可：统一见
  `projects/pv_pvod_day_ahead/report_cn.md` 第 2 节和 `projects/pv_pvod_day_ahead/config.yaml` 中的
  `data_source` 配置，不在本目录放数据压缩包。
- **读后立刻写摘抄**到 `projects/pv_pvod_day_ahead/literature/reading_notes/`（每篇一个文件，命名
  `<firstauthor-year>-<slug>.md`）：记录页码或章节、图表号、原句短引或
  忠实转述、可直接用于复现的数字与单位。每条至少写：论文身份（题名/
  DOI/期刊年份）、页码与图表号、数字和单位、与研究的判断和不确定性、
  是否需要回原文核对。摘抄是阅读笔记（非整篇全文转储），可以提交入库；
  下次先读摘抄，需要核对原文时用 `paper_reader.py find` 回本地 `.txt`
  定位片段，不重读全篇。
- **面向实验的省 token 分层拆解流程（2026-12-23 起采用）**：优先用
  `scripts/paper_digest.py`（瘦入口脚本，模块拆分为同目
  录 `digest_cfg.py`（维度正则与阈值）、`digest_doc.py`（`PaperDoc`
  文本清洗与页码定位）、`digest_sec.py`（`SectionParser` 章节解析与无重
  叠分块）、`digest_pick.py`（`EvidencePicker` 维度打分与句级优选））：
  1. `digest <txt> --profile baseline|deep|spec` 按实验维度抽取带页码证
     据片段（默认缓存到仓库根下本地忽略目录 `cache/paper_digests/`，打印压缩比）。
     实测正文压缩至全文的 **约 7%–30%**（减少约 70%–93% 的全文输入
     字符），只把浓缩证据包交给模型阅读，**不把整篇 PDF/txt 放进上下文**；
  2. 模型阅读证据包后按实验需要写精简摘抄笔记（只收复现公式、固定参
     数、输入窗口、切分、指标分母、后处理与代码许可，不搬运无关文献综
     述），日后查单篇只读对应 `.md`；
  3. 公式符号在 PDF 文本层丢失、表格嵌图片或跨栏断句时，用本工具的
     `read <txt> --page 9-10`（按 PDF 页区间直读，不受小节切分误差影
     响）或 `read --match <regex>`，以及 `paper_reader.py find` **定点回
     查原文小节**核实数字与页码，不凭印象补写。

## 2026-12-23 新归档（由根目录移入，本地 PDF 不入 Git）

根目录下载的 12 个 PDF 中，11 篇为新归档，1 篇（Yang J et al. 2024）
是已有 STLAN 正式版的重复下载（仅 IEEE Xplore 下载时间水印不同），
重复件留在本地备份目录，活动目录保留既有正式版。根目录的
`PVODdatasets_v1.0.zip`（与数据目录副本 sha256 相同）与 `refs.rar`
已移入本地备份，根目录不再留压缩包。

| 规范文件名 | DOI | 用途 |
|---|---|---|
| Zhang J et al - 2015 - Baseline_and_target_values_for_regional_and_point_PV_power_forecasts_Toward_improved_solar_forecasting.pdf | 10.1016/j.solener.2015.09.047 | 基线/目标值规范 |
| Yang D et al - 2020 - Verification_of_deterministic_solar_forecasts.pdf | 10.1016/j.solener.2020.04.019 | 预测验证规范 |
| Bergmeir C et al - 2018 - A_note_on_the_validity_of_cross-validation_for_evaluating_autoregressive_time_series_prediction.pdf | 10.1016/j.csda.2017.11.003 | 时间序列交叉验证 |
| Zhang X et al - 2019 - A_Solar_Time_Based_Analog_Ensemble_Method_for_Regional_Solar_Power_Forecasting.pdf | 10.1109/TSTE.2018.2832634 | 非深度基线 AnEn（OSTI 接收稿） |
| Mayer M et al - 2021 - Extensive_comparison_of_physical_models_for_photovoltaic_power_forecasting.pdf | 10.1016/j.apenergy.2020.116239 | 非深度基线：物理模型链 |
| Larson D et al - 2016 - Day-ahead_forecasting_of_solar_power_output_from_photovoltaic_plants_in_the_American_Southwest.pdf | 10.1016/j.renene.2016.01.039 | 非深度基线：NWP 最小二乘 |
| Perera M et al - 2024 - Day-ahead_regional_solar_power_forecasting_with_hierarchical_temporal_convolutional_neural_networks_using_historical_power_generation_and_weather_data.pdf | 10.1016/j.apenergy.2024.122971 | SOTA 参考：HTCNN（**更正：原文无官方代码链接，Data availability 声明数据无权限分享**；西澳区域屋顶汇总任务） |
| Tortora M et al - 2026 - MATNet_multi-level_fusion_transformer-based_model_for_day-ahead_PV_generation_forecasting.pdf | 10.3389/frai.2026.1891798 | SOTA 候选：MATNet（有源码 `arco-group/MATNet`；原实验未来天气为真实气象代理非 NWP） |
| Sima Q et al - 2025 - Multi-scale_fused_Graph_Convolutional_Network_for_multi-site_photovoltaic_power_forecasting.pdf | 10.1016/j.enconman.2025.119773 | SOTA 备选：MSF-GCN（有源码 `QiSima/PV_MSFGCN`；多站图卷积） |
| Yang F et al - 2025 - A_novel_clustering-ensemble_learning_model_for_day-ahead_photovoltaic_power_forecasting.pdf | 10.1016/j.engappai.2025.112281 | SOTA 备选：聚类集成 LagBoostNet（树集成，含滞后功率特征） |
| Yuan L et al - 2025 - Multistep_photovoltaic_power_forecasting_based_on_multi-timescale_fluctuation_aggregation_attention_mechanism_and_contrastive_learning.pdf | 10.1016/j.ijepes.2024.110389 | SOTA 备选：MFA-attention（主打 4 h 超短期多步场景） |

这批 PDF 的本地全文检索文本与 `projects/pv_pvod_day_ahead/literature/index.json` 均已生成。2026-12-23
已用 `paper_digest.py` 完成面向实验关键信息的摘抄（只收实验参考要点、
每条带 PDF 页码与公式/表号、标注迁移风险与待核项，并非全文转储）：

## 阅读摘抄总索引（下次先读笔记，不要直接读全文 PDF）

| 摘抄文件（均在 `projects/pv_pvod_day_ahead/literature/reading_notes/`） | 对应论文 | 实验角色与一句话定位 |
|---|---|---|
| `larson-2016-nwp-least-squares.md` | Larson 2016 `10.1016/j.renene.2016.01.039` | 非深度基线已完成统一协议适配（14.24%，95% CI 13.81–14.68）：仅 NWP GHI+θz 的 OLS（`x0=1`）可迁移；Table 3 功率 RMSE 按铭牌容量归一化；原文无 `[0,cap]` 裁剪记录，统一协议按 clip 适配 |
| `zhang-2019-anen.md` | Zhang X 2019 `10.1109/TSTE.2018.2832634` | AnEn 已运行，结果 14.343%；核对现有代码与 Eq.1–5 一致；Table III 参数在文本层为图片（`13.5` 检索为 0），已于 2026-12-25 渲染 PDF p.7 目视核对为 EDAC/NAM 行一致 |
| `mayer-2021-physical-chains.md` | Mayer 2021 `10.1016/j.apenergy.2020.116239` | 物理链适配依据：32,400 链代号全表；原文 nRMSE 分母为白天均值（非容量！）；Simple 链与最优 nRMSE 链仅差 0.5 pp，支撑不做 32,400 测试集选优 |
| `zhang-2015-baselines-targets.md` | Zhang J 2015 `10.1016/j.solener.2015.09.047` | 基线规范：DA 基线用 NWP/物理链，15MA–4HA 用云量持续；NRMSE by capacity 口径；备用成本置信区间定义不可与 bootstrap CI 混淆 |
| `yang-2020-verification.md` | Yang D 2020 `10.1016/j.solener.2020.04.019` | 验证规范：nRMSE（含 capacity-normalized）不可跨场景比技巧（同变率/同框内比排名可用）；推荐 RMSE skill 与“气候态+晴空持续”凸组合参考 |
| `bergmeir-2018-cv-validity.md` | Bergmeir 2018 `10.1016/j.csda.2017.11.003` | 时序 CV 规范：K-fold 无修改合法仅限纯自回归固定 p 嵌入且残差无序列相关（Ljung–Box 检验），欠拟合时低估误差；支撑主协议坚持时间截点 |
| `zhang-2026-cross-unet.md` | Zhang Y 2026 `10.1038/s41467-026-73817-3`（含正式补充材料闭环） | Cross-Unet：正文明确原站号 0/4/7/8（S-1..4=station00/04/07/08）；代码默认 6 NWP+7 历史=13 通道且用 StandardScaler（论文与补充材料文字写 Min-Max）；补充材料 Note 2/10/11 与 Table 8 1-day 明细已回填（表内 MAE/MSE 经 `MSE/(1−R²)` 反推为归一化尺度非 MW 原值；S-1/2/3 对最强基线 R² 仅高 0.001–0.004）；16 h 间隙需显式对齐，CPU 先过试运行校验 |
| `ouyang-2025-mstfcn.md` | Ouyang 2025 `10.1186/s42162-025-00531-7` | MSTFCN：Original 为过去 24 h LMD + 未来 24 h NWP→功率，L=T=96；**原文 p.4 明确 `chronologically` 7:1:2**（更正此前未写顺序记录）；nRMSE 分母为均值（0.379=37.9%）；ACC 逐日算再平均；10 次初始化均值；L=T 形状不变便于改时间戳迁移 |
| `tao-2024-ptfnet.md` | Tao 2024 `10.1016/j.apenergy.2024.123825` | PTFNet：14 特征、增强加 6 个具体物理/太阳特征共 20；160 步输出截取最后 96 步提交（跳过前 16 h 间隙）+ 夜间 90° 置零后处理（我方框不采用 90°）；A100 20 epochs；超参表在补充材料 |
| `liu-2025-cdg.md` | Liu M 2025 `10.1016/j.enbuild.2024.115212` | CDG：6 站 N=8 域；指标在容量标幺上按**全天 96 点（含夜间）**算（RMSE ~0.09 不可与白天 12.93% 直接比）；Table 1 日期为 UTC 日线索；M 是否含 power 原文有歧义；结构最复杂且无码，宜只作原设置参考 |
| `yang-2024-stlan.md` | Yang J 2024 `10.1109/TSTE.2023.3326887` | STLAN：`hold_data_conflict` 铁证存档（15 候选站选 50 km 内 6 站，原文自身混写 6/剩 6 邻居；5:00–19:45 固定白天 DL=60；8:3 与 7/3 月份不符）；不再复现 |
| `perera-2024-htcnn.md` | Perera 2024 `10.1016/j.apenergy.2024.122971` | HTCNN：**无官方代码且数据不可分享**；区域屋顶 101 邮编层级聚合，Dark Sky 天气输入无 GHI，历史含 lag-1d 功率（`D−1` 08:00 越界）；指标为 18h 日均功率分母日均 nRMSE；不建议优先另立区域案例 |
| `tortora-2026-matnet.md` | Tortora 2026 `10.3389/frai.2026.1891798` | MATNet：有码 `arco-group/MATNet`；**原实验 `fw` 未来天气用真实未来气象记录作代理（非 NWP 预报）**；Hebei=PVOD `station00`，跨站 zero-shot RMSE 0.0763 是完美天气代理+1h 含夜间口径，不可直接当业务 NWP 结果；固定 200 epochs |
| `sima-2025-msfgcn.md` | Sima 2025 `10.1016/j.enconman.2025.119773` | MSF-GCN 备选：有码 `QiSima/PV_MSFGCN`；多站图卷积，输入长 96，预测 16/48/96 步；写“7 站、容量 6–27 MW”与 PVOD metadata 最大 35 MW 不符；输入是否含未来 NWP 待查码 |
| `yang-2025-clustering-ensemble.md` | Yang F 2025 `10.1016/j.engappai.2025.112281` | 聚类集成备选：树集成 LightGBM/CatBoost+聚类，非独立新机制；lag `k=49,98,147` 与“前 1/2/3 天”文字矛盾；Optuna 调参、簇内 55/10/35；不优先 |
| `yuan-2025-mfa-attention.md` | Yuan 2025 `10.1016/j.ijepes.2024.110389` | MFA-attention 备选：主打 4 h 超短期 lead（归未来超短期独立案例，不混日前）；TS2Vec 对比学习选相似日；`7:2:1` 原文写 train,test,val 顺序歧义；无码 |
| `asghar-2024-ann-review.md` | Asghar 2024 | 既有 ANN 综述笔记（保留未改） |
| `khouili-2025-dl-review.md` | Khouili 2025 `10.1016/j.esr.2025.101735` | 既有 DL 系统综述笔记（保留未改） |

## 2026-12-23 二次补档（5 篇论文 + NC 正式补充材料，用户自行下载后归档）

用户下载后由助手从仓库根目录核验并归档，根目录已清理干净。全部通过
`%PDF-` / `%%EOF` 首尾标记、页数与文本抽取一致性核验；PDF 抽取由
`paper_reader.py` 在 `pypdf` 缺失时自动回退到本机 `ml` 环境已预装的
**PyMuPDF（`pymupdf`）**（未安装任何包）。补下的 Cross-Unet 正文重复件
（与已归档 PDF sha256 完全相同）已移入本地忽略的备份目录（不入 Git、不删除）。

| 归档文件（5 篇在 `projects/pv_pvod_day_ahead/literature/papers/`，补充材料在 `projects/pv_pvod_day_ahead/literature/supplementary/`） | DOI / 说明 | 完整 sha256 |
|---|---|---|
| `Persson C et al - 2017 - Multi-site_solar_power_forecasting_using_gradient_boosted_regression_trees.pdf` | `10.1016/j.solener.2017.04.066`（14 页） | `147bdfabea2176b05d7d91de9a0c5478de34203791e609c636827688ee91e68f` |
| `Luo P et al - 2025 - PMWC_A_hybrid_framework_based_causal_inference_and_multi-scale_feature_fusion_for_day-ahead_PV_power_forecasting.pdf` | `10.1016/j.renene.2025.124753`（14 页；正式卷期 `Renewable Energy 257 (2026)`） | `1c0456471be1bd58d172a4cbebc359d7da93318c7ce19b69b640331c2ee5c251` |
| `Dolara A et al - 2015 - Comparison_of_different_physical_models_for_PV_power_output_prediction.pdf` | `10.1016/j.solener.2015.06.017`（17 页） | `558b9f0e57a544866ddfa2cf3d4a5f644789a65dceacc6f8d450d362f32062b9` |
| `Snoek J et al - 2012 - Practical_Bayesian_Optimization_of_Machine_Learning_Algorithms.pdf` | arXiv:1206.2944v2（12 页；NIPS 2012 正式页 2951–2959） | `9863ea49c983f3fce20baba203f798431e6808f231353a694b7d57c8caa59d68` |
| `Bergstra J et al - 2012 - Random_Search_for_Hyper-Parameter_Optimization.pdf` | JMLR 13 (2012) 281–305（25 页，OA） | `01e88a175a36afa399e05dc97dce9c5de980130445269cc0e5100d0471887029` |
| `zhang2026_naturecomm_supplementary.pdf`（本地忽略目录 `projects/pv_pvod_day_ahead/literature/supplementary/`） | 2026 NC 官方 Supplementary Information 正式完整 PDF（26 页，55,161,393 字节精确一致） | `03ce789f208d419a343a648ba66598479c3468d2ac29d9dacf5c3cf8e82d814a` |
| `zhang2026_peer_review_file.pdf`（本地忽略目录 `projects/pv_pvod_day_ahead/literature/supplementary/`） | 2026 NC 官方 Transparent Peer Review File 完整 PDF（87 页，全部审稿报告与作者逐条回复，2026-12-23 归档） | `7f7650f4cab87799f0b9b3a78f87247d6422ef0156a5936ef390f270715f4650` |

- **补充材料状态（已闭环）**：正式完整补充材料已归档在
  `projects/pv_pvod_day_ahead/literature/supplementary/zhang2026_naturecomm_supplementary.pdf`（本地忽略
  目录不入 Git），全文已抽取到本地 `projects/pv_pvod_day_ahead/literature/text/zhang2026_naturecomm_
  supplementary.txt`（同样忽略）。其 **Note 2（含 Table 2–3 NWP 配置）、
  Note 10（超参与 encoder 层数）、Note 11（Table 18–19 变量与符号）与
  Supplementary Table 8（NWP 1-day 逐站 R²/MSE/MAE）**均已核实并回填进
  `projects/pv_pvod_day_ahead/literature/reading_notes/zhang-2026-cross-unet.md`。旧的
  `zhang2026_naturecomm_supplementary.pdf.part` 残片及其早期短摘均已
  作废清理，正式引用以完整 PDF 和 `zhang-2026-cross-unet.md` 笔记为准。

**PDF 齐缺结论（2026-12-23 二次更新）**：`projects/pv_pvod_day_ahead/literature/papers/` 现有 **31 篇
PDF**（原 26 + 新 5），全部完整可用并配有本地 `.txt` 与 `projects/pv_pvod_day_ahead/literature/index.json`
元数据索引（31 条）。**本次计划核对的全部目标论文和主补充材料均已收齐**；
唯一仍未单独下载的是通用时序模型 Crossformer 的 PDF（属 `method_control_hold`
暂缓的通用方法对照，非领域基线、不阻塞当前主线）。

阅读摘抄总索引新增 5 条（均在 `projects/pv_pvod_day_ahead/literature/reading_notes/`）：

| 摘抄文件 | 对应论文 | 实验角色与一句话定位 |
|---|---|---|
| `persson-2017-gbrt.md` | Persson 2017 `10.1016/j.solener.2017.04.066` | **通读核实为 `k=1..6 h` 小时级超短期多步预测（非日前）**，含大量历史滞后功率且 NWP 用云量降水（PVOD 缺）；不能直接进日前主表，但给出有价值 GBRT 领域超参先验（终节点 J=6、ν 0.01–0.1、M≤200、subsample 0.5–1）；分母为各站训练集最大实测功率宏平均 |
| `luo-2025-pmwc.md` | Luo 2025/2026 `10.1016/j.renene.2025.124753` | PMWC（因果推断 PCMCI + BiLSTM/TCN/GAF-ResNet50 + 小波 + 交叉注意力）重型混合模型，无码、未给超参搜索范围；原文写 **test loss 早停**、stride=1 重叠滑窗 5 折 CV、全序列高斯平滑/LOF/Min-Max 泄漏隐患；用 Table 2 全天功率 std 经 `1−RMSE²/Var` 精确复现报告 R²，证明其 RMSE 0.41/1.43 MW 是**含夜间零功率口径**，不可与白天 12.93% 比；维持备选且不建议复现 |
| `dolara-2015-physical-models.md` | Dolara 2015 `10.1016/j.solener.2015.06.017` | 实测气象驱动（非 NWP）物理组件模型对比，仅 6 个夏日小组件；`NMAE%` 按净容量且只算白天，`WMAE%` 按总实测能量；结论“复杂 I-V 模型无明显优势、标定数据比 4P→5P 更关键”，支撑物理链不堆复杂组件模型、不把原文 1–2% NMAE 当 NWP 目标 |
| `bergstra-2012-random-search.md` | Bergstra & Bengio 2012 JMLR `13:281–305` | 随机搜索优于网格搜索的“低有效维度”原理（网格在关键维只试少量点）；指导训练折内调参用对数尺度随机采样、统一试验预算 S 并报告试验分布，内层验证严格按时间顺序 |
| `snoek-2012-bayesian-opt.md` | Snoek 2012 NIPS 25 / arXiv:1206.2944v2 | Spearmint 实践准则：推荐 **EI 采集函数**（免调 κ/ξ）与 **ARD Matérn 5/2 核**替代过度光滑的 RBF 核，强调对 GP 核超参数做 MCMC 边缘化（积分采集函数式 6）；成本感知与并行建议，Optuna TPE 使用时同预算与训练集内验证约束

## 2026-12-30 跨方向共享文献归档（与 LLM 子项目共用原稿/文本/切片）

本次围绕“LLM 提示支路是否真起作用、LLM-none 基线怎么设、国内工程应用期刊基线谱系”新增 **6 篇光伏业务与工程评估视角独立笔记**（均在 `reading_notes/`）：
[tan-2024-llm-eval-controls.md](reading_notes/tan-2024-llm-eval-controls.md)、[jin-2024-pap-pv-adaptation.md](reading_notes/jin-2024-pap-pv-adaptation.md)、[nie-2023-patchtst-baseline-spec.md](reading_notes/nie-2023-patchtst-baseline-spec.md)、[ma-2026-pllm-load-baselines.md](reading_notes/ma-2026-pllm-load-baselines.md)、[qiao-2026-qwen-wind-engineering.md](reading_notes/qiao-2026-qwen-wind-engineering.md)、[ge-2025-cov-time-llm-baselines.md](reading_notes/ge-2025-cov-time-llm-baselines.md)。

- 消融与统计评估控制：`tan-2024-llm-eval-controls.md`（对应 LLM 方向笔记 `tan-2024-llm-ablation.md`）；
- 领域基线与重编程适配规范：`jin-2024-pap-pv-adaptation.md`（对应 LLM 方向笔记 `jin-2024-time-llm-pap.md`）；
- 通道独立基线规范：`nie-2023-patchtst-baseline-spec.md`（直接引用本机既有 PatchTST PDF 与既有 `.txt`，未复制）；
- 国内核心期刊基线组合与指标口径核查：`ma-2026-pllm-load-baselines.md`、`qiao-2026-qwen-wind-engineering.md`、`ge-2025-cov-time-llm-baselines.md`（最后一篇链接既有 LLM 精读笔记 `ge-2025-cov-time-llm.md`）。

**跨方向不重复落盘约定（2026-12-30 起）**：

- 若一篇论文同时在 LLM 提示方向与光伏业务方向形成笔记，**两个方向的笔记分开写、用相对 `.md` 链接互相关联**；但论文 PDF 原稿只保留一份（本机既有 PDF 在旁工作区或 LLM 目录的，原地按路径引用，不复制进本目录 `papers/`）。
- 全文 `.txt` 与证据切片同样只保留一份：本次新增的共享文本在 `projects/llm_short_term_pv/literature/text/`（本地忽略），证据切片在根目录 `cache/paper_digests/`（本地忽略）；查询具体原文片段用 `scripts/paper_reader.py find` 回该单份 `.txt`。
- 所有共享资产的唯一路径、SHA256、阅读层级和双向笔记对应关系统一登记在 `projects/llm_short_term_pv/literature/catalog/literature_assets_20261230.json`；GitHub 参考代码快照统一放根目录本地忽略的 `cache/ref_code/`（清单见同目录 `github_refs_20261230.json`），仓库图件随该快照保留一份，不另导出重复图片。
- **注意本机路径与 Markdown 链接区别**：本文件上文所述 31 篇 PDF 是文献库既有收藏；在当前 `main` 工作区中，它们位于本机旁工作区 `D:\Project\renewable-power-forecasting` 的对应 `papers/` 目录（本地路径以反引号给出）。Git 忽略的 PDF/txt/切片路径**不要写成 Markdown `[]()` 链接**，以免干净 CI 环境运行 `repo_check.py` 报断链。
- **指标核查提醒（来自本次全文精读）**：部分中文 PDF 字体映射会把 `MSE` 抽成 `EMS`（马敏涵 2026 文表 12–13），且该文表内 R² 数值与式(22) 在同测试集下存在内部不一致，笔记已逐项标注，引用数字前先看对应笔记。

**2026-12-30 路径规范化（合并到主线工作区时）**：本文与上述笔记原记录于旁工作区时使用的旁工作区绝对路径（`renewable-power-forecasting-main`），已统一改为本仓库根路径 `renewable-power-forecasting`（原旁工作区是同一仓库的另一个 checkout）；`.txt` / 证据切片 / `cache/ref_code/` 等本地忽略资产仍按该唯一路径引用，未复制。`literature_assets_20261230.json` 与 `index.json` / `literature/README.md` 已同步更新。

更新：2026-12-30 |
