# PVOD 高引方法与领域基线候选筛选（2026-12-22，含方向调整）

配套表：`method_register.csv`（当前 20 条；由同目录 `build_register.py`
一键生成，本地生成后按 `.gitignore` 白名单可提交入库）。
执行方案与规则：`projects/pv_pvod_day_ahead/report_cn.md` 第 3 节（旧版复现方案已并入）。

## 当前有效原则（2026-12-22 方向调整，优先于下方历史过程记录）

1. **领域论文（field-paper）基线第一优先级**：光伏/太阳能预测领域期刊或
   领域会议论文中提出的方法才是 domain baseline；通用 ML 与通用时序模型
   （XGBoost、Random Forest、DLinear、PatchTST、TimesNet 等）一律只作
   **方法对照（method control）**，不得计入领域基线名额。
2. **现状（2026-12-23 起，2026-12-29 同步 Larson 状态）**：AnEn 已完成
   PVOD 统一协议适配（14.34%，95% CI 13.88–14.83）；Larson 2016 单站
   NWP-GHI OLS 适配已完成（14.24%，95% CI 13.81–14.68）；物理模型链只有
   简化适配版（19.05%，非原论文完整复现）。详见
   本文件末尾“执行结果与复核记录”。此前流程按通用模型引用数排
   `first_wave`（PatchTST/TimesNet/TimeMixer）并把 PVOD 领域应用论文排在
   「不挤掉当前工作」之后，导致通用模型挤占了领域基线位置。该执行顺序
   **现已废止**。
3. `build_register.py` 已同步调整 `decision`：
   - 通用序列模型（TimesNet、TimeMixer、iTransformer、Crossformer、
     Transformer、TFT、LSTM）改为 `method_control_hold`（暂缓的方法对照）；
     PatchTST 保留 `blocked_cpu_smoke` 但注明属通用方法对照且算力阻断。
   - 已完成统一 87 折的 XGBoost、Random Forest 与 DLinear 适配保留
     `reproduced_unified`，注明为方法对照而非领域基线；LightGBM 为
     `existing` 内部基线。
   - 已读全文并确认用 PVOD 的领域论文（Ouyang 2025 **MSTFCN**、Tao 2024
     **PTFNet**、Liu 2025 **CDG**）标为 `field_baseline_candidate`；
     Yang 2024 因公开数据站数冲突保留 `hold_data_conflict`；Cross-Unet
     属领域论文方法，但因输入含历史功率/LMD 与全量 CPU 训练算力受限
     标为 `field_candidate_hold`（原记“S-2 映射冲突未解”已于
     2026-12-23 查清：论文正文明确原站号为 0/4/7/8，S-2=station04，
     系官方仓库 CSV 文件名标签错位）。
4. **领域基线候选补充清单（非深度经典方法 + 深度领域方法）统一维护在**
   `projects/pv_pvod_day_ahead/literature/pv_forecasting_reviews_2024_2026_cn.md` 文末
   「补充：领域论文基线专项候选」一节，本文件不再重复粘贴同一份清单，
   避免两处不同步。下一步由用户与助手**共同查阅文献、共同选定**后再把
   选中的非深度基线补进 `build_register.py`（本次不擅自写新模型代码）。
5. OpenAlex 引用数：原 17 条的引用数为 2026-12-22 同库快照。2026-12-22
   追加检索时 OpenAlex 匿名日预算已耗尽（接口提示需自带 API key），
   故新增文献一律**先不填引用数**，避免混用不同来源或编造数字；后续
   在同一来源（OpenAlex 带 key）统一补录并写查询日期。

---

## 以下为 2026-12-22 上午的检索与执行历史记录（保留作过程溯源）

### 历史检索步骤（可复做，注意 OpenAlex 现需 key）

1. 用 OpenAlex 取 PVOD 原文记录
   `https://api.openalex.org/works/https://doi.org/10.1016/j.solener.2021.09.050`
   → `W3205172610`，`cited_by_count=138`（2026-12-22 快照）。
2. 取施引记录：`/works?filter=cites:W3205172610&sort=cited_by_count:desc&per-page=50`。
   前几名包括 Tao et al. 2024 (Applied Energy, 126)、
   `A hybrid energy storage ...` (67)、BP-AdaBoost (66)、
   Inception-ResNet+Informer (59)、综述 (58)、
   fine-grained temporal attention (55)、CDG (32)、MSTFCN (22)。
   它们是“引用 PVOD 的论文”，不自动等于“用 PVOD 做实验”。
3. 从 2026 Nature Communications 论文
   （10.1038/s41467-026-73817-3）找到其 PVOD 基线仓库
   [ZjuMachine/PV-power](https://github.com/ZjuMachine/PV-power)：
   Apache-2.0，main commit
   `bfd6bd5080ee33f2fff0395fd0c394c9ab8fcb2a`（2026-05-06），
   README 列出 patchtst、timesnet、timemixer、crossformer、transformer、
   cyclenet、patchmlp、paifilter 等通用时序模型。它的 Cross-Unet 是 2026
   新领域方法，不算“高引”。
4. 对每个候选方法原文，用 OpenAlex 的 `works` 记录取
   `cited_by_count`（同为 2026-12-22，`citation_source` 写入登记表），
   通过 GitHub API 取官方仓库、最新 commit 和 SPDX license。
   这些计数多数落在 arXiv 或会议记录上，未对版本去重；年代和领域
   不同的引用数不可横向当质量分，只用于筛候选。
5. 对 Tao 2024、fine-grained attention、CDG、MSTFCN 四个 PVOD 高引
   施引方法做了 GitHub repository search；没搜到公开代码不能作为
   排除理由。当时先下载全文阅读（下载链接见同目录
   `download_list_2026-12-22.md`）。

### 历史第一批记录（原 `first_wave`，已废止该执行顺序）

原 `decision=first_wave` 曾列 PatchTST (7445)、TimesNet (4577)、
TimeMixer (1992)，理由均为通用序列模型引用高且在 ZjuMachine 仓库有
PVOD 入口。**这三者都是通用时序模型，不是光伏领域论文基线**，现已改入
`method_control_hold`（PatchTST 为 `blocked_cpu_smoke`）。

### 全文阅读后的判断（仍然有效）

- **Tao 2024（PTFNet）-> `field_baseline_candidate`**：p8 明确用 PVOD
  的 station01 和 station08，NWP 提前 28–54 h，输入过去 LMD + 次日 NWP
  + 6 个物理衍生量，输出 24/36/40 h，最后截 24 h 作为提交。训练/验证/
  测试 7:1:2，**没写是否按时间顺序**；没有公开代码。要复现需从全文搭
  PyTorch 模型，且过去 LMD 窗口必须按 D−1 08:00 BJT 业务时点可见性裁剪。
- **Yang 2024（STLAN）-> `hold_data_conflict`**：引用 [33] 是 PVOD 原文，
  也说时间是 2018-07 到 2019-04、15 min，但 p2–3 写“15 alternative
  power plants”并选“50 km 内 6 个 neighbour sites”。PVOD v5 只有
  10 站、没有 15 站候选池；目标站也需推定，公开数据映射不成立，暂缓。
- **Liu 2025（CDG）-> `field_baseline_candidate`**：p3 用 PVOD 6 个站
  (00/01/02/04/07/08)；p7 给出清楚的时间切分 train <2019-04-01、
  val 4 月、test ≥2019-05-01；W=14 天历史 LMD/NWP + 次日 NWP -> 次日
  96 步。方法是 CDG（Bi-LSTM + NWP correction + domain generalization），
  切分最清楚但模型结构最复杂、复现成本最高，测试期集中在末期单季节。
- **Ouyang 2025（MSTFCN）-> `field_baseline_candidate`**：p10 用 PVOD
  station01/08，输入过去 24 h LMD + 未来 24 h NWP -> 未来 24 h 功率
  （另有 FMD 增强），7:1:2 在 p.4 明确写为 `chronologically divided
  into non-overlapping`（按时间顺序、互不重叠，未列具体日期截点）；
  无公开代码。MSTFCN 为纯卷积时序结构、中等复杂度，是未实现领域候选中
  **建议优先动手**的一篇；注意历史 LMD 24 h 窗口不能紧挨 `D` 日目标
  起点顺推（否则覆盖 `D−1` 08:00 后未观测时段），须显式截取在 `D−1`
  08:00 BJT 前（如 `[D−2 08:15, D−1 08:00]`）并做泄漏检查；原文 nRMSE
  分母为均值而非容量。

### 已执行结果记录（2026-12-22）

- PatchTST：`blocked_cpu_smoke`（S-1=station00，1 epoch 20.1 min，未复现；
  只跑 S-1 是因为 S-2 在论文 Table 1 为 station04 而仓库 `S-2.csv` 为
  station01，冲突未解决）。产物说明见同目录 `patchtst/README.md`。
- XGBoost、Random Forest：`reproduced_unified`（87 折
  business_day_ahead，nRMSE 14.06/13.84 为当时 1 seed 历史记录），属方法
  对照；当前 3 seeds 均值结果（XGBoost 14.07%、RF 13.77%）汇总在
  `projects/pv_pvod_day_ahead/report_cn.md` 4.4 节。
- DLinear 外生适配：`reproduced_unified`（nRMSE 16.74%，n=104,467 白天
  样本；非原单变量设置，属方法对照适配版）。
- 探索性后验测试（非领域基线、非确认改进）：`lgbm_full_p48`（12.876%，
  差 −0.058pp）与训练天数 gate（阈值 60 时 12.796%，事后试 4 个阈值）。

### 复现工具与环境

- 文献读取统一用 `scripts/paper_reader.py`（无硬编码
  解释器路径）：`.txt` 输入零第三方依赖；`.pdf` 输入需当前环境装有
  `pypdf`（声明在 `requirements.txt`）。抽取全文文本只在本地 `projects/pv_pvod_day_ahead/literature/text/`
  （不入 Git），优先对已抽取的 `.txt` 用 `outline` 和 `find`。
- CPU 与线程规范（**2026-12-22 历史约束，现已废止**：现行规则允许全 CPU
  并行与 GPU 训练，见 `AGENTS.md`）：当时记录为最多 8 CPU 线程、禁用 CUDA；
  深度模型正式跑之前先做单站 1 epoch smoke 记录耗时与依赖的做法仍建议保留。
- 引用数不是质量分；不能确认无泄漏的随机 7:1:2 切分不用于主比较。

### 参考链接

- PVOD 原文 DOI: <https://doi.org/10.1016/j.solener.2021.09.050>
- 2026 Nature Communications: <https://www.nature.com/articles/s41467-026-73817-3>
- ZjuMachine PV-power: <https://github.com/ZjuMachine/PV-power>
- SoDa CAMS McClear 服务（作者案例晴空数据来源）:
  <http://www.soda-pro.com/web-services/radiation/cams-mcclear>

## 2026-12-23 执行计划：非深度领域基线实验与复核循环

已定范围：先完成 B 组三篇非深度领域基线——AnEn（Zhang 2019）、
Mayer & Gróf（2021）物理模型链、Larson（2016）NWP 最小二乘。
有源码的 SOTA（Cross-Unet、MATNet 等）排在基线之后，另册处理（HTCNN 经下文全文核查无官方源码，不计入有源码候选）。
三篇基线均在现有 PVOD v5 数据和 `business_day_ahead` 87 折 /
105,083 条白天样本上做统一协议适配；不追原论文数据或原设置列。

执行顺序与验收：

1. 逐篇完成方法与 PVOD 的映射记录、独立脚本与配置、3–5 折烟测、
   全 87 折运行。输出写到
   `projects/pv_pvod_day_ahead/reports/<method>_business_day_ahead/`；逐样本预测
   parquet 只留本地，汇总 CSV/JSON 入库。现有 7 个模型只作参考，
   不称为最终模型，不改它们的主结果。
2. 每轮复核代码与结果：逐行代码检查、指标由保存预测复算、样本覆盖与
   折一致性、业务时点与训练截止断言、与原文公式和固定参数核对。
   疑点必须先查原文/资料再改，不能凭印象；无法取得全文或无法验证的
   部分记为 blocked，不冒充复现。
3. 复核发现问题即修改，再次复核；循环至复核无问题或确认受阻，
   最多 10 轮。全程无人值守，不中途交互；结束统一汇报。

## 2026-12-23 执行结果与复核记录

- 第 1 轮（AnEn）：逐项核对 Zhang et al. 2019 的 EDAC 公式
  Eq.1/3/4/5、Table III 的 EDAC/NAM 参数（tau_delta=13.5,
  a1=200, a2=1, N=5, b1=0.3）与 PVOD 字段。发现与现有 7 个
  参考模型不一致：它们把预测裁剪到 [0, cap_mw]，而 AnEn 原实现
  未裁剪，有 1,127 条预测超容量。已将 AnEn 预测按同一物理上界
  裁剪；nRMSE 由 14.376% 改为 14.343%，并在 summary 中记为
  统一协议的适配。旧输出另存于本地忽略的备份目录（不入库）。
- 第 2 轮（AnEn）：从保存的预测 parquet 独立复算 nRMSE=14.343%；
  keys、y、cap 与主表 105,083 行逐一相同；87 折与主折表一致；
  `edac_fallback` 共 165 条、分布 8 折。确认无公式/时间逻辑/
  样本覆盖问题。原文 DHI 经 NWP GHI、DNI、cosz 闭合推导；论文
  的单站 EDAC 与 Table III 单 NWP 参数作为适配。
- 第 3 轮（物理链）：Mayer & Gróf 2021 的出版社全文返回 403，
  OpenAlex/Semantic Scholar 都只给出 ScienceDirect CC-BY 链接；
  另一份作者学位论文库有反自动访问页，未绕过。无法核对 32,400
  组合的具体公式，故只实现透明的简化适配物理链，不把它算作
  原论文复现；输出 role=`adapted_physical_baseline`、
  decision=`field_baseline_adapted_partial`。
- 第 4 轮（物理链）：独立复算 nRMSE=19.054%、105,083 行；
  预测 finite、无超容量、无负值；与 nwp_direct 相关系数 0.966。
  固定假设：DHI 闭合、Liu-Jordan 等向转置、Marion-2017 physical
  IAM（只作用于直射）、NOCT=45 C、gamma_pdc=-0.004/C、
  逆变器 0.96、无遮挡。上述均写入报告 summary.json，不调参。
- 第 5 轮（Larson 2016）：OpenAlex 与 Semantic Scholar 均无 OA
  副本；摘要只提“NWP 最小二乘”与三个变体，未给出变量集和
  公式；不凭摘要编实现，登记 blocked_full_text，无结果。
- 收尾：方法登记更新到 20 行（3 条新增 baseline）；新增
  `anen_baseline.py`（AnEn）与 `physical_chain.py`（简化物理链）
  及配置；结果目录和文档已登记。复核未再发现数值/覆盖/时点错误；
  Mayer & Gróf 全文与 Larson 全文的不可达是已证实的外部受阻项。

## 2026-12-23 文献归档与后续筛选结论（补充）

- 用户在根目录下载 12 个 PDF：11 篇新归档到 `projects/pv_pvod_day_ahead/literature/papers/`，按
  `第一作者姓 首字母 et al - 年 - 标题.pdf` 命名；1 篇 Yang J et al.
  2024（STLAN）是已有 IEEE 正式版的重复下载（仅 Xplore 下载时间水印
  不同），活动目录保留既有正式版，重复件移入本地备份。
- 根目录 `PVODdatasets_v1.0.zip`（与 `projects/pv_pvod_day_ahead/data/raw/` 副本
  sha256 相同）与 `refs.rar` 已移入本地备份；根目录不再有 PDF/zip/rar。
  `projects/pv_pvod_day_ahead/literature/index.json` 与本地 `projects/pv_pvod_day_ahead/literature/text/` 已由 paper_reader index 重建
  （26 个 PDF）；**截至该次归档时尚未写 `reading_notes/` 摘抄**（注：这是 12-23 归档时点状态，摘抄随后已补写，索引见 `projects/pv_pvod_day_ahead/literature/README.md`）。
- 原文获取状态更新：Mayer & Gróf 2021、Larson 2016 全文现已归档；
  Larson 从 `blocked_full_text` 改为 `full_text_archived_pending`；
  物理链仍保留 `field_baseline_adapted_partial`（不是 32,400 链
  完整复现），待按原文复核。已归档的基线/方法原文清单见
  `projects/pv_pvod_day_ahead/literature/README.md`。
- 讨论后的候选选择（源码优先，不按 PVOD 原文锁定；2026-12-23 已按
  全文摘抄复核更正事实性描述，详细证据见 `projects/pv_pvod_day_ahead/literature/reading_notes/` 对应
  笔记）：
  - 第一顺位 **Cross-Unet**：Nature Communications 2026、官方完整
    源码（注：`use_cross_unet.py`/`data_loader.py` 等文件头为 NVIDIA
    专有许可，只本地用不入库）、原文用 PVOD 原站 **0/4/7/8**（正文
    明确 `originally labeled 0, 4, 7, and 8`，S-1..S-4=`station00/
    04/07/08`）。S-2 映射已查清为官方仓库 CSV 命名错位，不再作为
    阻塞限制；但输入含历史功率+LMD 需另列非 NWP-only 表，且纯 CPU
    训练须先过 1 折 1 epoch smoke 机时闸门。
  - 第二顺位 **MATNet**：有官方源码（`arco-group/MATNet`）、日前
    多步；原文主数据为 Ausgrid（26 户聚合），且全文核实其未来天气
    支路 `fw` 用的是**未来真实气象记录构造的代理而非真实存档 NWP**
    （3.2 节自曝）；外部集 Hebei 即 PVOD `station00` 但其 zero-shot
    RMSE 0.0763 属完美天气代理+1 h 含夜间口径，不能直接预期我方
    真实 NWP 结果，只能作改通道适配候选。
  - **HTCNN**：Applied Energy 2024；**更正：经全文核查无官方代码
    链接，且 Data availability 声明作者无权限分享数据**（此前“有
    官方源码”系误记）；做西澳区域屋顶光伏汇总、天气输入为不含
    GHI 的 Dark Sky 7 特征、历史含 lag-1d 功率，不混单站主表，且不
    建议优先为其另立区域案例（是否彻底移出待用户定）。
  - PMWC、PTFNet、CDG、MSTFCN、MSF-GCN、聚类集成、MFA-attention
    均放备选；STLAN 因站点数据冲突暂缓。
- 后续主实验完成后的敏感性计划：先按各论文切分复验（时间顺序
  7:1:2；随机 7:1:2 仅泄漏诊断；CDG 的时间切分；80/10/10；
  逐日重训 vs 月内固定截点），再在训练集内做嵌套/时间顺序超参
  搜索（随机搜索、必要时贝叶斯优化），同调参预算、多种子；不能
  用测试集调参，主表结果不因事后调参而替换。
- 这次归档仍缺的论文原文：PMWC（10.1016/j.renene.2025.124753）、
  Bergstra & Bengio 2012（随机搜索）、Snoek et al. 2012（贝叶斯优化）。
  （注：以上 3 篇已于 2026-12-23 二次补档收齐，见
  `projects/pv_pvod_day_ahead/literature/README.md` 二次补档表。）
