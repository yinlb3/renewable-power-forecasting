# Larson et al. (2016) — NWP 最小二乘日前光伏功率预测（实验复现摘抄）

- **身份**：Larson, D. P., Nonnenmacher, L., & Coimbra, C. F. M. (2016).
  *Day-ahead forecasting of solar power output from photovoltaic plants
  in the American Southwest*. Renewable Energy, 91, 11–20.
  DOI `10.1016/j.renene.2016.01.039`（无官方开源代码，纯线性回归易自写）。
- **本地文件**：`projects/pv_pvod_day_ahead/literature/papers/Larson D et al - 2016 - ...Southwest.pdf`；
  文本缓存 `projects/pv_pvod_day_ahead/literature/text/` 同名 `.txt`（共 10 页）。
- **页码约定**：下文 `p.X` 均指 PDF/文本抽取页序（`===== PAGE n`）；
  对应期刊页码 = PDF 页码 + 10（PDF p.1 = 期刊 p.11）。
- **摘抄方法**：由 `paper_digest.py --profile baseline` 抽取证据包后，
  用 `paper_digest.py read` 定点核对 4.1、4.3、4.4 节与 Table 3 原文。
- **项目角色**：B 组非深度领域基线（待实现 `larson` 基线），适配到统一
  `business_day_ahead`（87 折 / 105,083 白天样本），**不进原论文设置列**。

## 1. 数据、站点与业务时间口径

- **站点（p.2，2.1 节）**：美国加州圣迭戈县两个非跟踪（fixed-tilt）电站：
  CCA（坐标 32.959°, -117.19°；两个相距约 200 m、各 500 kWp 的停车场
  阵列，北场朝西南约 20°、南场正南）与 LCC（33.074°, -117.230°；单
  停车场朝西南约 30°）。各 **1 MWp（铭牌峰值容量）**。
  地面实测功率与 GHI 原始为 **15 min 平均**（p.3），建模时聚合为
  **小时平均（hourly-averaged）功率与 GHI**（p.1 摘要、p.7 Table 3 注）。
- **白天样本定义（p.5 Fig.4 注与 4.2 节）**：剔除夜间，天顶角阈值
  **θz > 85° 为夜间剔除**（即白天 `θz <= 85°`），与我方
  `cosz > cos(85°)` 边界基本一致（严格 `<` 与 `<=` 差一个等号点）。
  - 注意：Table 2 注中抽取文本显示 `night ≡ qz <= 85°`，系 PDF 字体
    符号错位；结合 Fig.4 注 `ignoring night values (qz > 85°)` 与 4.1
    正文，夜间定义明确为 `θz > 85°`。
- **NWP 来源与起报（p.3，2.2 节）**：
  - NAM：NOAA 区域模式，约 12 km × 12 km 网格；每日 00Z、06Z、12Z、18Z
    起报，1–36 h 为逐小时分辨率、39–84 h 为 3 小时间隔；地面向下短波
    辐射 DSWRF 即 GHI（GFDL-SW 辐射方案），另有 TCDC 总云量（0–100%，
    转 CC 时除以 100 得 0–1，见 Eq.2 注释 `0=clear, 1=overcast`）。
  - RDPS：加拿大环境部模式，10 km × 10 km 网格；每日 00/06/12/18Z
    起报，**本文只用 00Z 起报**（与 NAM 对齐公平比较）；RDPS **没有
    GHI 直接预报，只有 TCDC**（p.3 末）。

## 2. 方法变体与核心公式（第 3 节）

原文摘要所称“three variations / 三个 NWP 变体”实质是 **GHI 来源
不同、但 GHI→PO 映射共用同一个 OLS 线性模型**：

1. **Persistence 基准（3.1 节，Eq.1）**：`ŷ_{t+τ} = y_t`，取 `τ = 24 h`
   （日前持续法）。注意它指“前一日同时刻值”，对本文 NAM/RDPS 00Z
   起报报次日/次日前景而言，在我们业务时点 `D−1` 08:00 BJT 下，
   `t−24h` 对 `D` 日白天**大部分尚未观测**，不可引入我方协议。
2. **云量→GHI 确定性转换（3.2 节，Eq.2）**：
   `GHI = GHI_CS × [0.35 + 0.65 × (1 − CC)]`。
   - `CC` 为 NWP 的 TCDC（0 晴空至 1 全阴）；`GHI_CS` 为晴空 GHI，采用
     参考文献 [43–45]（Ineichen / Perez 系列）的**气团无关（airmass
     independent）晴空模型**。对应 NWP 变体 `RDPS_CC`、`NAM_CC`、
     `NAM*_CC`（带 `*` 表示空间平均版）。
3. **空间平均效应（3.3 节，Eq.3）**：站点与 NWP 格点距离用球面余弦
   定理计算；报告 **naive（最近单格点）** 与 **100 km 半径内所有格点
   等权平均**（`NAM*_GHI`、`NAM*_CC`）两类输入（100 km 约 200 节点）。
4. **GHI → 功率 OLS 核心模型（3.4 节，Eq.5–7）**：
   - 线性预测函数 `f(x, w) = w^T x`，约定 `x_0 = 1`（截距列）。
   - 损失函数 `J(w) = ||Xw − y||₂²`（Eq.6），最优权重 `w* = argmin`
     （Eq.7），普通最小二乘闭式解。
   - **自变量明确只有两个（原文 p.5 正文）**：`n = 2`，
     **`x₁ = GHI_hat`（NWP 或 CC 模型给出的预测 GHI），`x₂ = θz`（天顶角）**。
     加入 `θz` 的理由是原文“让模型编码时间/日内位置信息”。
   - 因此设计矩阵共 **3 列**：`[1, GHI_hat, θz]`（θz 用度或弧度只改变
     `w₂` 数值缩放，不改变拟合功率）。

## 3. 指标定义与分母（极易混淆，4.1 节 p.5）

- 误差定义 `e_i = y_i − ŷ_i`（Eq.12）；MAE、MBE（Eq.8–9）。
- `RMSE = sqrt((1/N) Σ e_i²)`（Eq.10）。
- **forecast skill `s = 1 − RMSE / RMSE_p`**（Eq.11），其中 `RMSE_p`
  是 **persistence（τ=24 h）的 RMSE**（基于同一评估样本/同一尺度）。
- 式 (13) 的 `nRMSE`：**`sqrt((1/N) Σ (e_i / ȳ)²)`，分母 `ȳ` 是评估期
  实测真值的均值**（不是装机容量！）。
- **Table 3 的 PO 误差与 Table 2 的 GHI 误差分母不同（p.5–7 表注）**：
  - Table 2（GHI）：`RMSE [%]`、`MAE [%]` 的分母是该时段**实测平均 GHI
    （515 W/m²）**。
  - Table 3（功率 PO）：`MAE [%]`、`MBE [%]`、`RMSE [%]` 表注明确写
    **`relative to the rated plant capacity of each site (1 MWp)`，分母
    是铭牌容量 1 MWp**！这一口径与我方 `nrmse_cap_pct`（分母 `cap_mw`）
    **一致**。摘要与结论里的“annual RMSE 11.7–14.0% / 10.2–12.4%”也是
    容量口径；Table 4 的 `nRMSE 0.24–0.33` 则是均值口径，不可混用。

## 4. 训练/测试切分与原文主要结果

- **主切分（p.5–6，4.3 节与 Table 3 注）**：两站与 NWP 重叠期
  **2013-09 至 2014-11 共 18 个月**，**奇数月作训练集、偶数月作测试集**
  （刻意打破时间顺序以覆盖四季；原文明确说明此点）。小时级样本。
- **跨年切分（4.4 节，p.6–7）**：用 RDPS_CC 作输入（因其 2011–2014
  四年连续，而 NAM 只有 2013-09–2014-11 的 18 个月），分别只用 2011、
  2012 或 2013 单一年份训练，在后续年份（2012–2014 等）测试。
- **Table 3（PDF p.7，容量 1 MWp 归一化，奇数月训/偶数月测）**：

| 站点 | 方法（GHI 来源） | 测试 MAE% | 测试 MBE% | 测试 RMSE% | 测试 skill s |
|---|---|---:|---:|---:|---:|
| CCA | Persistence | 8.8 | −0.5 | 14.7 | — |
| CCA | RDPS_CC | 8.4 | 0.2 | 11.5 | 0.21 |
| CCA | NAM_GHI（单格点） | 8.5 | −0.3 | 11.3 | 0.23 |
| CCA | NAM*_GHI（100 km 平均） | 8.4 | −0.2 | 11.0 | 0.25 |
| CCA | NAM_CC | 8.8 | 0.1 | 11.6 | 0.21 |
| CCA | NAM*_CC | 8.5 | 0.4 | 11.2 | 0.23 |
| LCC | Persistence | 7.2 | −0.3 | 12.0 | — |
| LCC | RDPS_CC | 7.3 | 0.6 | 9.8 | 0.19 |
| LCC | NAM_GHI（单格点） | 7.3 | 0.2 | 9.5 | 0.21 |
| LCC | NAM*_GHI（100 km 平均） | 7.2 | 0.3 | 9.3 | 0.23 |
| LCC | NAM_CC | 7.7 | 0.4 | 9.8 | 0.18 |
| LCC | NAM*_CC | 7.3 | 0.6 | 9.5 | 0.21 |

- **结论与现象（p.6–8，4.3–4.4 与第 5 节）**：
  - 三个 NWP 功率变体的测试 skill `s` 都只有 **0.18–0.25（约 19–25%）**，
    彼此非常接近；GHI 输入本身的 skill 差异（10–24%）经 OLS 映射后明显
    收敛，原因是 **OLS 拟合修正了 NWP 辐照的系统偏差（MOS 作用）**。
  - 在 47%（CCA）/ 49%（LCC）的测试小时点上，persistence 绝对误差反而
    更小（温和气候、天气稳态持续多），但总体 RMSE 输给 NWP 模型。
  - 跨年测试 nRMSE（均值口径）约 0.24–0.33（如 CCA 用 2011/2012/2013 训
    后在 2014 测都得 0.24）；作者强调**测试年份自身的气候差异对误差
    的影响大于训练年份选择**（p.6）。
  - 预测误差在日出日落偏过预测、白天主体时段偏低估（p.7，Fig.7）；
    将两站聚合（Combined 2 MWp）可小幅平滑超 20% 容量的严重过预测事件。
  - 作者明确指出：本 OLS 模型**未把温度作为输入**（p.6：“temperature
    effects ... are not an input to the GHI to PO model”）。

## 5. 后处理与裁剪（原文核对结论）

- **原文未报告对功率预测做 `[0, cap]` 裁剪或夜间置零后处理**：4.2 节
  明确写 GHI 评估“No post-processing or MOS ... have been applied”
  （指 GHI 直接评估前不做 MOS，而非 OLS 功率后处理）；全文无 clipping /
  truncation / bounded 相关陈述（`paper_digest` 的 `postprocess_clip`
  维度在全文正文未匹配到非负裁剪规则）。
- 含义：OLS 对 `[1, GHI, θz]` 在夜间或低 GHI 时会给出负值（原文用
  θz>85° 滤掉夜间后仍有截距正负偏移，误差分布峰值略偏负 <0，p.6 Fig.6
  注写的是 negative errors = over-prediction，符号定义以 e=y−ŷ 为准）。

## 6. 迁移到我方 PVOD `business_day_ahead` 的适配决定与风险

- **可实现变体**：仅 `NWP GHI → OLS [1, nwp_globalirrad, θz] → y` 单站
  版本（对应 `NAM_GHI` naive 形式）。**不可实现/不硬凑的变体**：
  - `RDPS_CC` / `NAM_CC` 等云量转 GHI 变体：PVOD 自带 7 个 NWP 列无
    TCDC 云量字段（仅有 GHI、DNI、温度、湿度、风速、风向、气压，Yao 2021
    p.3 已核），且无本地原始 TCDC 栅格；不得用 LMD 实测云量或自拟代理冒充。
  - 100 km 空间平均变体（`*`）：PVOD NWP 已插值到单站，无周边格点场。
- **切分适配**：不用原文奇偶月混切与整年训测，直接按统一滚动月折训练
  （`valid_bjt < train_cut_bjt`，月首 −16 h）与测试；训练行过滤、白天
  样本筛选与 `pvod_forecast.py` 主协议完全一致。
- **θz 输入**：用 `np.degrees(np.arccos(cosz))`（单位固定为度并写入
  summary 配置；OLS 对单位缩放不变）。
- **裁剪统一协议**：统一按 `np.clip(pred, 0, cap_mw)`（对齐主表 7 模型
  和 AnEn 已执行的协议适配），并在 `summary.json` 注明这是统一协议后
  处理、原文未报告裁剪。OLS 用 `np.linalg.lstsq`（float64），无随机种子。
- **预期位置与结论边界**：它与我方 `linear_sw_cosz`（`[1, GHI, cosz]`，
  14.15%）是近亲（θz 与 cosz 单调非线性相关），预期 nRMSE_cap 在 ~14%
  档；价值是作为**有 DOI 文献依据的 NWP-OLS 领域锚点**，不是新机制，
  不要期待接近 `lgbm_full`（12.93%）。原文 `s`（对 t−24h persistence）
  和均值口径 nRMSE **均不进入主对比表**，主表只报 `nrmse_cap_pct` 及
  对合法基线的配对 bootstrap 差值。
- **与现有模型的区分**：实现时不得只给 `linear_swdown`（只有 `[1,GHI]`）
  或 `linear_sw_cosz` 换名充当 Larson；必须显式用 `θz` 自变量并保留独立
  配置与登记项（`larson2016_nwp_ls`）。
