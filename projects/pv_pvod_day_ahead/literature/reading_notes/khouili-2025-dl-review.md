# Khouili et al. 2025 — DL for Solar and PV Power Forecasting: Systematic Review

**身份**：Energy Strategy Reviews 59: 101735 (2025)；DOI
[10.1016/j.esr.2025.101735](https://doi.org/10.1016/j.esr.2025.101735)；
18 页，2024–2026 年短期/日前综述中 2025 年引用第一（OpenAlex 105）。
本地 PDF：`projects/pv_pvod_day_ahead/literature/papers/Khouili O et al - 2025 - ...systematic_review.pdf`。
**范围**：系统文献综述（SLR），从 Web of Science 155 篇初筛到 **26 篇**的
深度学习/太阳能光伏预测论文；不是 NWP-based 专题综述。

## 可复用摘抄

- **p.1（摘要）**：26 篇中 LSTM 出现 **32.69%**、CNN **28.85%**；小波变换
  是最常见的数据分解方法，Pearson 相关是最常用特征选择；最常见输入特征为
  ambient temperature、pressure、humidity。全文未提 PVOD。
- **p.2（NWP 角色）**：原文将 NWP 放在“physical methods”一侧：
  “numerical weather prediction (NWP) models ... for physical methods. While
  NWP models are frequently employed to predict weather conditions up to 15
  days ahead ... the pricey equipment ... and unavailability of early-hours
  forecasts.” → NWP 是物理法/外部预报源的背景，并非本文按 DL 架构分类的
  主轴。
- **p.11, Table 7（PV power forecasting 输入频次）**：
  Ambient temperature 11；Humidity 10；Historical PV power 10；Global solar
  irradiance 6；Wind speed 6；GHI 5；DHR 3；Wind direction 3；Rainfall 2；
  Cell temperature 2；Current phase average 1；UV index 1。**NWP 未列入此表。**
- **p.11, Table 8（太阳辐射预测输入频次）**：Ambient temperature 5；Pressure
  4；Wind speed 4；Humidity 3；Historical GHI 3；Wind direction 2；
  precipitation 1；Bright sunshine hours 1。**同样没有 NWP。**

## 全文词频（用于判断“是否以 NWP 为中心”，不是方法占比）

全文（含参考文献）`NWP` 2 次（第 2 页同段）、`numerical weather` 1 次（第 4
页既有综述的 RQ 表），`weather forecast` 0 次。它没有统计“多少篇用 NWP”的
表；Table 7/8 的输入频次是更直接的证据：**NWP 是背景词，不是高频输入特征。**
**下次引用看 p.1、p.2、p.11 Table 7/8；若需逐字引文再回 PDF。**

## 与我们研究的关系

- 该综述选取的 26 篇结果主要按 DL 结构（LSTM/CNN/混合）和观测气象输入来
  组织，而非按 day-ahead NWP 建模流程组织；不能据此认为日前 NWP 不重要。
- 可作为“文献里 NWP 出现频率低”的证据，但不适合作为我们 87 折上的
  领域论文 baseline——“用了 PVOD/NWP 的预测论文”应另取。
