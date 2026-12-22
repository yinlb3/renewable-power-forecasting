# PVOD 参考资料索引

更新：2026-12-22。

**本地目录纪律与入库边界**：

- `refs/papers/` 是**本地论文 PDF 目录**：本地只放 PDF，平铺、不按主题
  建子目录；**PDF 因出版商版权原因一律不入 Git**（`.gitignore` 全局
  忽略 `*.pdf`，已从 Git 索引移除但本地磁盘文件完整保留）。
- `refs/text/` 是**本地抽取全文文本目录**（同名 `.txt`）：全文文本同样
  只留本地、**不入 Git**。阅读优先对 `.txt` 用 `paper_reader.py` 的
  `outline` / `find` 分层查段（零额外依赖）。
- **入库的内容**（不含出版商全文）：总索引 `refs/index.json`（只含页数、
  字数、标题候选与检索词频等元数据）、更名与检索记录 `refs/catalog/`、
  阅读摘抄与原文必要短段引用 `refs/reading_notes/`、以及本文件。
- `refs/supplementary/` 是本地补充材料目录：下载的补充材料 PDF 和
  未下完的 `.part` 残片均不入 Git（`.part` 也不作为正式引用依据）。
- 文件命名：`<第一作者姓 首字母> et al - <年份> - <标题下划线>.pdf`。

## 核心文献与哈希核验（本地 PDF 核验用）

由于 PDF 不入 Git，换机器后重新收齐 PDF 放进本地 `refs/papers/` 时，
可用下表完整 sha256 核对是否与原文件完全一致（2026-12-22 实测计算）。

| 文件名 | DOI / 说明 | 完整 sha256 |
|---|---|---|
| `Yao T et al - 2021 - A_photovoltaic_power_output_dataset_Multi-source_photovoltaic_power_output_dataset_with_Python_toolkit.pdf` | PVOD 原文，*Solar Energy* 230 (2021) 122–130；DOI `10.1016/j.solener.2021.09.050` | `30bc689e697bf2b7df7f9c254b386d02ecfa9ff3515241f4ffa31acc7b79ca35` |
| `Zhang Y et al - 2026 - Rethinking_the_use_of_deep_learning_methods_for_photovoltaic_power_forecasting.pdf` | 2026 后续论文，*Nature Communications*；DOI `10.1038/s41467-026-73817-3` | `4de2f2ccb5c356c6238e8107cbcb469eba9578ccf39da1995591774622c6cfe4` |
| `Asghar R et al - 2024 - Artificial_Neural_Networks_for_Photovoltaic_Power_Forecasting_A_Review_of_Five_Promising_Models.pdf` | ANN 光伏综述（2024） | `13cac311e937d1b88bd6bc3febedd28be9167b384adfd281c3b9ebcac643b3b7` |
| `Khouili O et al - 2025 - Evaluating_the_impact_of_deep_learning_approaches_on_solar_and_photovoltaic_power_forecasting_A_systematic_review.pdf` | 深度学习光伏/太阳能系统综述（2025） | `1b20c66429224431b65a13d5b0de4838379c877c2c0b6d6186b3a217f76ab994` |

已入库的阅读笔记与原文短摘：

- `refs/reading_notes/zhang-2026-naturecomm-note2-excerpt.txt`：Note 2 的
  NWP lead 窗口（+28 至 +54 h，每日 WRF 一跑、ECMWF 12 UTC 初始化）原文摘录。
  2026-12-22 时完整补充材料只下到约 21 MB（本地 `.part` 残片连接停滞，
  已取消 Git 跟踪且不作为正式引用来源）；Note 2 的结论以该摘录与 PVOD
  原文正文 28–54 h 窗口描述互相印证，正式发表前建议补下完整官方补充材料
  再复核一次页码。
- `refs/reading_notes/asghar-2024-ann-review.md`：Asghar 2024 综述阅读笔记。
- `refs/reading_notes/khouili-2025-dl-review.md`：Khouili 2025 综述阅读笔记
  （其参考文献 [17][18] 提供了 Larson 2016 与 Zhang 2019 AnEn 的经典线索，
  DOI 已经 Crossref 核准，见 `docs/pv_forecasting_reviews_2024_2026_cn.md`）。

## 其余本地归档论文（同一命名规则）

- 通用时序/架构方法对照（非领域基线）的 arXiv/会议 PDF（文本在本地
  `refs/text/`）：`Nie Y et al - 2023`（PatchTST）、`Wu H et al - 2023`
  （TimesNet）、`Wang S et al - 2024`（TimeMixer）、`Liu Y et al - 2024`
  （iTransformer）、`Zeng A et al - 2023`（DLinear/LTSF-Linear）、
  `Lim B et al - 2021`（TFT）、`Vaswani A et al - 2017`（Transformer）。
  以上文件在本地 `refs/papers/` 均有完整 PDF，其页数与标题索引见
  已入库的 `refs/index.json`。
- 已下载并读全文的 4 篇 PVOD 施引领域论文：`Tao K et al - 2024`
  （PTFNet，*Applied Energy*）、`Yang J et al - 2024`（STLAN，*IEEE TSTE*）、
  `Liu M et al - 2025`（CDG，*Energy and Buildings*）、`Ouyang Z et al - 2025`
  （MSTFCN，*Energy Informatics*，开放获取）。全文阅读结论与决策见
  `work/pv_public/methods/screening_notes.md` 与 `docs/pv_forecast_cn.md`
  第三部分。
- 原 `energyinformatics2025_pvod.pdf` 与 Ouyang 2025 是同一 PDF
  （sha256 相同），重复副本已归入本地历史归档（不入 Git），活动文献
  目录只保留统一命名的一份。

## 作者代码、McClear 输入与参考图

- `refs/PVODataset_repo/`（只留本地、Git 忽略、不随仓库分发）：作者 GitHub
  仓库 `yaotc/PVODataset` 的本地副本（commit `c74e41c`），上游 MIT
  LICENSE 保留在该目录内。仅 `src/utils.py` 做了 `np.NaN -> np.nan`
  兼容别名修改，作者算法未改；`src/Demo_Kpv.py`、`src/demo_K_pv.ipynb`、
  `src/SampleCode.ipynb` 均为作者原件。
- McClear 晴空输入（`refs/PVODataset_repo/datasets/McClear/` 下的
  `s7_clr_data_17-19.csv`、`s7_clr_data.csv`、`s7_clr_data_6-7.csv`）：
  来自 SoDa 网站的 CAMS McClear 服务（Yao et al. 2021 第 126 页脚注 4，
  `http://www.soda-pro.com/web-services/radiation/cams-mcclear`），是作者
  下载的固定晴空输出、不在 PVOD v5 zip 内。这 3 个小 CSV 只留本地、
  不入 Git（整个 `refs/PVODataset_repo/` 目录均被忽略）。本地从原工作
  目录拷入即可运行作者案例。详细说明见 `work/pv_public/author_rep/README.md`。
- `refs/author_notebook_figs/`（已入库）：从作者 notebook 导出的原始输出图
  （`SampleCode` 与 `demo_K_pv` 图），用于对照官方图面结果，版权归原作。

## 新增文献与阅读规则

- 新下载的 PDF 只放本地 `refs/papers/`（平铺、PDF-only），不要放进 Git；
  用 `python -X utf8 work/pv_public/methods/paper_reader.py index refs/papers`
  （需要环境中有 `pypdf`）生成/更新本地 `refs/text/` 与 `refs/index.json`；
  `index.json` 不含正文句子，可随文献元数据一起提交，提交前核对
  `git status` 确认没有把 PDF 或 txt 加进去。
- PVOD 数据下载来源、版本、sha256 与许可：统一见
  `docs/pv_forecast_cn.md` 第 1 节和 `work/pv_public/config.yaml` 中的
  `data_source` 配置，不在本目录放数据压缩包。
- **读后立刻写摘抄**到 `refs/reading_notes/`（每篇一个文件，命名
  `<firstauthor-year>-<slug>.md`）：记录页码或章节、图表号、原句短引或
  忠实转述、可直接用于复现的数字与单位。每条至少写：论文身份（题名/
  DOI/期刊年份）、页码与图表号、数字和单位、与研究的判断和不确定性、
  是否需要回原文核对。摘抄是阅读笔记（非整篇全文转储），可以提交入库；
  下次先读摘抄，需要核对原文时用 `paper_reader.py find` 回本地 `.txt`
  定位片段，不重读全篇。
