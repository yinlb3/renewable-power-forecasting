# PVOD 高引方法与领域基线候选筛选（2026-12-22，含方向调整）

配套表：`method_register.csv`（17 条；由同目录 `build_register.py`
一键生成，本地生成后按 `.gitignore` 白名单可提交入库）。
执行方案与规则：`docs/pv_forecast_cn.md` 第 3 节（旧版复现方案已并入）。

## 当前有效原则（2026-12-22 方向调整，优先于下方历史过程记录）

1. **领域论文（field-paper）基线第一优先级**：光伏/太阳能预测领域期刊或
   领域会议论文中提出的方法才是 domain baseline；通用 ML 与通用时序模型
   （XGBoost、Random Forest、DLinear、PatchTST、TimesNet 等）一律只作
   **方法对照（method control）**，不得计入领域基线名额。
2. **现状**：尚未复现任何领域论文基线。此前流程按通用模型引用数排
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
     属领域论文方法但非高引、S-2 映射冲突且算力受限，标为
     `field_candidate_hold`。
4. **领域基线候选补充清单（非深度经典方法 + 深度领域方法）统一维护在**
   `docs/pv_forecasting_reviews_2024_2026_cn.md` 文末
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
  （另有 FMD 增强），7:1:2 未写是否按时间；无公开代码。MSTFCN 为纯卷积
  时序结构、中等复杂度，是未实现领域候选中**建议优先动手**的一篇；历史
  LMD 24 h 窗口在 D−1 08:00 BJT 使用时全部已观测（D−1 00:00–08:00 或
  D−2 部分），只需核对原文具体窗口起点并做泄漏检查。

### 已执行结果记录（2026-12-22）

- PatchTST：`blocked_cpu_smoke`（S-1=station00，1 epoch 20.1 min，未复现；
  只跑 S-1 是因为 S-2 在论文 Table 1 为 station04 而仓库 `S-2.csv` 为
  station01，冲突未解决）。产物说明见同目录 `patchtst/README.md`。
- XGBoost、Random Forest：`reproduced_unified`（87 折
  business_day_ahead，nRMSE 14.06/13.84，1 个种子，未满足方案 3 seeds
  要求），属方法对照，结果汇总在 `docs/pv_forecast_cn.md` 第三部分。
- DLinear 外生适配：`reproduced_unified`（nRMSE 16.74%，n=104,467 白天
  样本；非原单变量设置，属方法对照适配版）。
- 探索性后验测试（非领域基线、非确认改进）：`lgbm_full_p48`（12.876%，
  差 −0.058pp）与训练天数 gate（阈值 60 时 12.796%，事后试 4 个阈值）。

### 复现工具与环境

- 文献读取统一用 `work/pv_public/methods/paper_reader.py`（无硬编码
  解释器路径）：`.txt` 输入零第三方依赖；`.pdf` 输入需当前环境装有
  `pypdf`（声明在 `requirements.txt`）。抽取全文文本只在本地 `refs/text/`
  （不入 Git），优先对已抽取的 `.txt` 用 `outline` 和 `find`。
- CPU 与线程规范：最多 8 CPU 线程、禁用 CUDA。任何深度模型正式跑之前
  先做单站 1 epoch smoke 记录耗时与依赖，再决定是否可行。
- 引用数不是质量分；不能确认无泄漏的随机 7:1:2 切分不用于主比较。

### 参考链接

- PVOD 原文 DOI: <https://doi.org/10.1016/j.solener.2021.09.050>
- 2026 Nature Communications: <https://www.nature.com/articles/s41467-026-73817-3>
- ZjuMachine PV-power: <https://github.com/ZjuMachine/PV-power>
- SoDa CAMS McClear 服务（作者案例晴空数据来源）:
  <http://www.soda-pro.com/web-services/radiation/cams-mcclear>
