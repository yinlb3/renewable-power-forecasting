# Asghar et al. 2024 — ANN for PV Power Forecasting: Five Promising Models

**身份**：IEEE Access 12: 90461–90485 (2024)；DOI
[10.1109/ACCESS.2024.3420693](https://doi.org/10.1109/access.2024.3420693)；
25 页，2024–2026 年短期/日前综述中 2024 年引用第一（OpenAlex 137）。
本地 PDF：`projects/pv_pvod_day_ahead/literature/papers/Asghar R et al - 2024 - ...Five_Promising_Models.pdf`。
**范围**：MLP、RNN、LSTM、GRU、CNN 五类 ANN 的独立/混合预测模型，不是
按“NWP-based vs 非 NWP-based”组织的综述。

## 可复用摘抄

- **p.1（摘要）**：综述认为，双向 GRU 和 LSTM“无论独立还是混合配置”预测
  精度更高；混合模型和升级后的元启发式算法也有突出表现。
- **p.7（预测时域）**：原文 “Short-term forecasting normally ranges from one
  hour to one day in advance. Some researchers describe the short-term
  forecasting horizon as spanning a few hours or even seven days [10].”
  → **短期术语本身不统一**；不能只凭 “short-term” 就把不同论文视为同任务。
- **p.2（模型分类）**：原文 “Physical models use numerical weather forecasts
  and satellite observations to predict solar radiation [14].”
- **p.8（输入变量）**：原文称影响精度的天气变量包括 solar irradiance、cloud
  formation、wind speed、humidity、temperature、aerosol concentrations；并引
  文献按重要性排序为 solar radiation、sunshine、wind speed、temperature、
  cloud cover、humidity。→ 讨论的是**观测/气象变量**，未把 NWP 作为一个
  单独输入类别系统统计。
- **图表**：Table 2（及续表）为独立 ANN 模型汇总；Fig.7 展示四个预测时域；
  Table 1 是评价指标汇总。**没有 NWP-based 方法的占比表或 NWP 输入频次表**。

## 全文词频（用于判断“是否以 NWP 为中心”，不是方法占比）

在正文（不含参考文献）检索：`NWP` **0** 次；`numerical weather` **1** 次；
`weather forecast` **2** 次。NWP 只在“物理模型/气象背景”处出现，未进入其
模型对比的主轴。全文未提 PVOD。**下次引用只需看以上 p.1/2/7/8 与 Table 1/2、
Fig.7；若需核实逐字引文再回 PDF。**

## 与我们研究的关系

- 该文不是“日前 NWP 预测”综述，不能用它的方法数量分布来代表日前业务。
- 其价值是说明短期/日前 ANN 模型族及评价指标，但不能替代 Tao/Liu/Ouyang 等
  使用 PVOD/NWP 的领域 baseline。
