# 待下载论文清单（2026-12-22）

引用数都是 OpenAlex `cited_by_count`（同一天）；不是跨领域质量分。
**没有公开代码不能作为排除理由**：先读全文再决定推不推。

## 优先请用户下载（4 篇 PVOD 施引、领域高质量）

这 4 篇都在 OpenAlex 的 PVOD（138 引用）施引列表前面，任务都是
day-ahead 光伏功率预测。下载后放入
`projects/pv_pvod_day_ahead/literature/papers/`，文件名用括号里的名字。

| 优先级 | 论文（venue） | 引用 | 链接 | 文件名建议 |
|---|---|---:|---|---|
| 1 | Tao et al., “Operational day-ahead photovoltaic power forecasting based on transformer variant”, *Applied Energy* 373 (2024) | 126 | https://doi.org/10.1016/j.apenergy.2024.123825 | `tao2024_transformer_variant.pdf` |
| 2 | Yang et al., “Day-Ahead PV Power Forecasting Model Based on Fine-Grained Temporal Attention and Cloud-Coverage Spatial Attention”, *IEEE Trans. Sustainable Energy* 15 (2024) / online 2023 | 55 | https://doi.org/10.1109/TSTE.2023.3326887 | `yang2024_fine_grained_attention.pdf` |
| 3 | Liu et al., “Day-ahead photovoltaic power forecasting based on corrected numeric weather prediction and domain generalization”, *Energy and Buildings* (2025) | 32 | https://doi.org/10.1016/j.enbuild.2024.115212 | `liu2025_cdg_nwp.pdf` |
| 4 | Ouyang et al., “Day-ahead photovoltaic power forecasting with multi-source temporal-feature convolutional networks”, *Energy Informatics* 8:68 (2025), open access | 22 | https://doi.org/10.1186/s42162-025-00531-7 | `ouyang2025_mstfcn.pdf` |

第 4 篇是 Springer Open，前面部分页面检索可见全文；直接 PDF 入口是
<https://energyinformatics.springeropen.com/counter/pdf/10.1186/s42162-025-00531-7.pdf>。
前三篇是 Elsevier/IEEE 的付费/机构访问论文；我没有绕过访问，
留给用户用机构权限下载。

## 可选：质量高但当前不是第一批

- DLinear / “Are Transformers Effective for Time Series Forecasting?”
  (AAAI 2023；6708 引用；DOI 10.1609/aaai.v37i9.26317)
  <https://doi.org/10.1609/aaai.v37i9.26317>
- iTransformer (ICLR 2024；4347 引用；DOI 10.48550/arXiv.2310.06625)
  <https://doi.org/10.48550/arXiv.2310.06625>
- TFT (Int. J. Forecasting 2021；5811 引用；
  DOI 10.1016/j.ijforecast.2021.03.012)
  <https://doi.org/10.1016/j.ijforecast.2021.03.012>
- “Recent Advances and Future Challenges of Solar Power Generation
  Forecasting” (IEEE Access 2024；58 引用；综述，不是方法)
  <https://doi.org/10.1109/ACCESS.2024.3496120>

## 已在本地（不用再下）

第一批三个方法的 arXiv PDF 已放在
`projects/pv_pvod_day_ahead/literature/papers/`（统一命名的 `.pdf`；抽取文本在 `projects/pv_pvod_day_ahead/literature/text/`，
见 `projects/pv_pvod_day_ahead/literature/README.md` 与 `projects/pv_pvod_day_ahead/literature/catalog/renames_2026-12-22.csv`）；shortlist 的
iTransformer、DLinear、TFT、Transformer 也已在同目录。

PVOD 原文和 2026 Nature Communications 已在
`projects/pv_pvod_day_ahead/literature/papers/`。

## 下载后先看什么（统一清单）

1. 论文到底用了哪些数据？是否真的用 PVOD，哪几个站、哪段时间？
2. 任务是不是 day-ahead 的 15min/整日功率？用的是什么 NWP/历史功率？
3. 划分/训练/验证/测试和特征可见时刻；有没有未来信息泄漏。
4. 指标、基准和数值；有没有对照（不能用单日图当验证）。
5. 方法是否核心贡献明确、能在合理算力下复现；没有代码就读到
   能按论文实现的细节程度。
6. 读完在 `method_register.csv` 的 `decision` 写成
   `continue`/`reject`/`read_more`，并写原因；不要只凭引用或代码判断。
