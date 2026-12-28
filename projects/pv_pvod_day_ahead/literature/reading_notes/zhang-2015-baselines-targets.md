# Zhang et al. (2015) — PV 预测基线与目标值框架（摘抄）

- **身份**：Zhang, J., Hodge, B.-M., Lu, S., Hamann, H. F., Lehman, B.,
  Simmons, J., Campos, E., Banunarayanan, V., Black, J., & Tedesco, J.
  (2015). *Baseline and target values for regional and point PV power
  forecasts: Toward improved solar forecasting*. Solar Energy, 122,
  804–819. DOI `10.1016/j.solener.2015.09.047`。
- **本地文本**：`projects/pv_pvod_day_ahead/literature/text/Zhang J et al - 2015 - ...forecasting.txt`。
  **页码约定**：`p.X` 为 PDF 页序（16 页）；期刊页码 = PDF 页码 + 803
  （PDF p.1 = 期刊 p.804）。
- **摘抄方法**：`paper_digest.py --profile spec` 证据包 + `read --page`
  定点核对第 4、5、7、8 页（规避 Table 1 单元格短行导致的分节截断）。
- **项目角色**：C 组领域基线定义规范参考；用于支撑我们主协议
  `business_day_ahead` 的基线取舍（为何 DA 基线用 NWP 类/物理链而非
  `t−24h` 裸持续法）以及指标口径说明。

## 1. 文献归纳的日前基线类型（1.1 节，p.2）

作者梳理太阳辐照与功率预测文献中的基线，分为三大类：

1. **Persistence（持续法）**：功率预测基线通常把日前功率设为 24 h 前
   （或 48 h 前等）的实测功率。作者指出绝大多数文献都会包含一个持续法
   作参照，但**地理位置不同，表现差异很大，比较模型优劣应覆盖多个地点**。
2. **NWP + 物理转换（不做偏差校正）**：NWP 预报经 POA 倾斜面辐照计算
   （标准公式如 Duffie & Beckman、Erbs 分离模型）后输入 PV 模型（如
   PVWatts——辐照与功率线性关系；PV-Lib/King 模型——含组件温度修正）。
   作者指出这类基线通常含温度修正，但**常不含风速、海拔或低入射角
   （IAM）等高级修正**。这与我们 `nwp_direct` 及简化物理链的做法完全
   对应。
3. **NWP 偏差校正 + POA + PV 模型**：先做 NWP 辐照偏差校正再走物理链。

## 2. 本文采用的具体基线公式（2.2、2.4 节与 3.1–3.2 节）

- **为什么不用纯气候均值当主基线（2.2 节，p.3）**：纯长期气候均值
  （climatology，整个预测期用一个常数平均）太简单、与样本表现脱节，
  作者明确选择**模式（model）方法与持续法（persistence）方法**作为
  基线框架的两个支柱。
- **15MA / 1HA / 4HA（超短与短临尺度）用 persistence of cloudiness
  （云量/晴空持续法，2.4 节 p.4–5）**：
  - 太阳功率指数 `SPI(t) = P(t) / P_CS(t)`（实测功率与晴空功率之比）；
  - 预测公式（式 1）：`P(t+1) = P(t) + SPI(t) × [P_CS(t+1) − P_CS(t)]`
    （代数上等价于晴空比值缩放 `P(t) × P_CS(t+1)/P_CS(t)`，即用当前
    晴空指数保持到未来、乘以未来晴空功率变化量）；
  - 晴空功率 `P_CS` 计算（p.5）：晴空大气温湿压廓线 + Streamer RTM
    辐射传输模型算地表 GHI/DNI + PV-Lib 中的 CEC 辐照到功率模型，
    设环境气温 300 K、无风。
  - **业务时点约束（迁移关键）**：此式使用 `t` 时刻当前实测功率 `P(t)`
    去报 `t+1`。对 15MA–4HA（目标在 1–4 h 后）在 `t` 时刻 `P(t)` 已观测；
    但我方统一 `D−1` 08:00 BJT cutoff 报 `D` 日白天 08:00–19:00 各点，
    目标点 `t` 距 cutoff 最远超过 10 h，**不能直接把 `t−24h`（同一时
    刻前一日功率）当 `P(t)` 代入**而不越界。
- **DA（日前）基线在案例中的实现（p.8，CAISO 案例）**：
  - 总装机约 4100 MW 的区域聚合；日前的功率基线用 **NAM GHI 预报经
    “辐照加权持续法”（persistence-weighted-by-irradiance）**：
    `P_da = P_c × (GHI_da / GHI_c)`，其中 `P_c` 是当前小时实测功率，
    `GHI_c` 是当前小时 NAM GHI 预报，`GHI_da` 是一或两天后的目标小时
    NAM GHI 预报（p.8 原式写 `Pc x GHIda=GHIda/GHIc` 中的除号 `=` 是
    `/` 字体映射）；
  - 还用 **PV-lib 物理链模型**作 DA 基线之一，并且对 PV-lib 或辐照加权
    持续法的预测结果**用预报日前紧邻 3 天的历史数据做线性回归去除系
    统偏差**（p.8）。若迁移该 3 天校正窗，必须严格限制其样本时间戳
    `< train_cut` / 业务 cutoff（其中当日早晨部分可用、预测目标前 3 个
    完整自然日均已观测）。
  - 正文结论句（p.8）：**DA 预测基线指 NAM 模型（或 PV-lib 模型），
    而 4HA、1HA、15MA 基线指 persistence 类模型**（原文：“The NAM
    model for the DA forecasts and the persistence model for the 4HA,
    1HA, and 15MA forecasts are accurate...”）。15MA persistence 的
    NRMSE by capacity 低至约 **1%**（15 分钟超短期自相关极强，不能拿
    15MA 的 1% 去衡量日前！）。
  - 夜间样本剔除规则（p.7，3.1 节）：剔除**实际功率或预测功率为 0 的
    夜间数据点**；DA/4HA/1HA 用 1 h 平均功率序列，15MA 用 15 min 平均。

## 3. 指标族与“目标值”方法（2.1、2.5–2.7 节）

- **四类指标（2.1 节 Table 1，p.3）**：统计类、不确定性量化/传播类、
  爬坡（ramp）特征类、经济指标类。除相关系数、偏度、峰度、误差分布、
  swinging door 指标等外，**多数指标越小越好**。明确区分 **按容量归一
  化的 NRMSE/MAPE（`NRMSE by capacity`、`MAPE by capacity`）**与 MW
  单位误差、相关系数、MaxAE 等。
- **目标值（target）不是拍脑袋定的固定误差数字（2.5 节 p.5）**：以基
  线预测为起点，按非爬坡段统一误差下降 `x%`、显著爬坡段误差下降 `y%`
  生成改进情景；爬坡阈值 `h` 取容量的 **10%**（swinging door 算法识
  别起止点，2.5–2.6 节）；目标水平由电网备用成本降低 **25%**（合作电
  网共识）反推得到 `x%` 和 `y%`（共评估 100 组 `x, y` 组合）。
- **备用成本与置信区间定义（2.7 节与 2.7 上文）**：非旋转备用每 MW 成
  本设为旋转备用的 **2 倍**（`C_MWns = 2 × C_MWs`，式 5）；15MA/1HA/4HA
  旋转备用与预测误差 **95% 置信区间 `h95`** 相关，DA 的旋转备用定义在
  DA 误差 **70% 置信区间 `h70`** 上，差异项与 `h95 − h70` 相关（p.6，
  这是电力市场备用成本口径，不是我们 bootstrap 置信区间的定义，切勿
  混淆成我们的 95% CI）。

## 4. 案例范围与对我方研究的启示

- **5 个案例（p.7）**：3 个单站点（Smyrna、Green Mountain Power GMP、
  Tucson Electric Power TEP）+ 2 个区域电网（CAISO 干热少云、ISO-NE
  多云湿润）。CAISO 数据期 2013-05-04 至 2013-10-30（夏秋季为主，作者
  提醒冬季预测特征可能不同）；GMP 案例数据期为 2013-05 至 2013-10，
  区域案例中 1-day / 2-day ahead 曾出现约 **23% 容量口径 NRMSE**（p.12
  提到“large errors (23% NRMSE by capacity for both 1- and 2-day ahead
  forecasts)”归因于山区多变云量与天气）。另有区域夜间基线 NRMSE by
  capacity 约 0.03–0.04（Table 5 ISO-NE 行，p.9，区域聚合 3–4% 容量
  口径 NRMSE，说明区域聚合平滑远大于单站）。
- **可直接用于本项目的引用点**：
  1. 领域公认的 DA 基线本就包含 **NWP 物理链 / PVWatts / PV-Lib 转换**
     与偏差校正 NWP，而不是只有持续法（支撑我们主表 7 模型中的
     `nwp_direct`、物理链和 AnEn 等非持续法领域参照的合法性）。
  2. 短时尺度（15MA–4HA）的持续法之所以误差很小（15MA 约 1% NRMSE），
     是因为 `P(t)` 紧贴预报时刻；**不能把 15MA 基线的定义或数字直接
     搬到 `D−1` 08:00 截点的日前预测**——这正是我们撤回 `t−24h` 输入
     并在报告中强调业务时点可见性的文献逻辑呼应。
  3. 本文是电力系统价值/备用成本视角的基线框架，**不研究机器学习超
     参调优或 87 折滚动验证**，不要把它的 target 百分比当作模型精度
     目标。
