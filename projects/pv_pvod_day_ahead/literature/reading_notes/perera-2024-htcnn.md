# Perera et al. (2024) — HTCNN（区域屋顶光伏分层卷积，纠错与暂缓依据）

- **身份**：Perera, M. et al. (2024). *Day-ahead regional solar power
  forecasting with hierarchical temporal convolutional neural networks
  using historical power generation and weather data*. Applied Energy,
  361:122971. DOI `10.1016/j.apenergy.2024.122971`（本地 PDF 18 页，
  PDF 页码 `p.X` 与期刊页脚页码一致，如 p.9 页脚标 9；开放获取 CC BY 4.0）。
- **摘抄方法**：`paper_digest.py --profile deep` 证据包 + `read --page
  9-11` 核对 4.1–4.3 数据、输入矩阵维度、式 (4)–(5) 指标公式与
  Mann–Whitney 检验说明 + `find` 全文检索代码链接与许可。
- **项目角色**：原计划曾列为“有官方源码、另立区域案例”的 SOTA 候
  选；本次通读核实后应**更正文档中的“有源码”记录，并不建议作为当
  前 PVOD 单站日前主线的区域案例优先对象**。理由见下。

## 0. 两个与既有筛选记录不符的重要事实（先读这里）

1. **没有官方源码链接，且数据明确不可分享**：
   - 全文检索 `github` / `gitlab` / `code is available` **均为 0 命中**；
     文中的 URL 只有数据提供方 `www.solaranalytics.com.au`、CC BY
     许可链接与参考文献链接。
   - **Data availability（p.15–16）原文只有一句**：
     **“The authors do not have permission to share data.”（作者没
     有权限分享数据）**。
   - 早期 README 与筛选笔记曾误记“HTCNN 有官方源码”，与原文 Code availability
     和 Data availability 不符；相关索引与筛选文档现已同步更正为“无官方
     代码、数据不可分享”。复现它必须从零自写，且原
     始 Solar Analytics 屋顶数据**非公开可自由再分发数据**。
2. **它不是 NWP 驱动单站模型，也不是标准 GHI 输入模型**：
   - 预测对象是**西澳电网 SWIS 区域屋顶光伏（241 个家庭屋顶 PV、101
     个邮编区域聚合）的小时级功率**；
   - 天气输入是 **Dark Sky API 的 7 个气象变量：风速、气温、UV 指
     数（UV index）、云量（cloud cover）、湿度、气压、露点
     （dew point）**（p.9）——**7 个变量里没有 GHI/太阳辐照**！而
     PVOD 的 NWP 只有 GHI、DNI、气温、湿度、风速、风向、气压 7 列，
     既无 UV、露点，Dark Sky 云量也不等于 PVOD 有的量；要把 HTCNN
     搬到 PVOD 必须整体更换天气输入体系（换成 NWP GHI 等），已经不
     是原论文输入配置。

## 1. 数据、空间层级与时间窗口（4.1–4.2 节，p.9）

- **区域与样本规模**：澳大利亚西澳最大的电网 **SWIS（South West
  Interconnected System，South West Interconnected System）**，覆
  盖约 261,000 km²，三分之一家庭装有屋顶光伏。采用 Solar Analytics
  提供的 **241 个屋顶 PV 系统**的发电序列，按所属**邮政编码
  （postcode）**分组，共 **101 个 postcode 区域**。
- **时段与分辨率（p.9）**：**2020-02-13 至 2021-02-28**（约 1 年），
  **1 小时（hourly）时间分辨率**。
- **空间气象站点聚类**：将 101 个 postcode 的中心经纬度用 **K-means
  聚成 20 个簇（20 unique clusters）**，以 20 个簇中心作为天气采
  集位置，从 Dark Sky API 获取天气；每个 postcode 用距离其最近的
  那个气象采集位置的天气特征。
- **预测时段与步长（p.9，4.2 节）**：每天只预测 **05:00 到 22:00
  （5 am to 10 pm）** 的功率，预测时域长度 **`h = 18 h`（18 个小时
  点，`t_i = 5, 6, ..., 22`）**——作者明确说 05:00 前和 22:00 后的
  功率在多数地点几乎全为 0，故不纳入预测（其夜间剔除是固定钟表时
  间段 05–22 时，不是动态太阳天顶角阈值）。
- **输入矩阵形状（p.9 原文拆解）**：
  - 单 postcode 输入特征矩阵大小 **`t × f = 18 × 14`**：作者解释为
    **过去 7 天的历史发电功率（7 列，即 lag-1d 到 lag-7d 的同小时
    功率值）+ 预测日当天的 7 个天气特征（7 列）**（7 + 7 = 14 列，
    18 行对应预测日的 18 个小时步；对于单 postcode 策略 weather 或
    历史列的具体对齐以 Section 3 符号定义为准，但 7 天历史功率列 +
    7 个预测日天气列的结构已由原文直接写明）。
  - **严重业务泄漏点（对 lag-1d）**：前 7 列历史功率含**前 1 天同小
    时功率（`t−24h`）**！在统一 `business_day_ahead` 的业务使用时点
    **`D−1` 08:00 BJT** 下，目标日 `D` 在 08:00 之后各小时的
    `D−1` 同小时功率**尚未观测**——HTCNN 的默认滞后输入结构与已
    撤回的主协议 `t−24h` persistence 属同类可见性问题。
  - **区域聚合 Direct 输入矩阵**：`18 × 7`，表示过去 7 天的历史区
    域功率序列对应的 7 列输入（p.9 原句：`input feature matrix (t ×
    f_AGG) is of size 18 × 7, which denotes the past 7 days of
    historical power generation values`）。

## 2. 三种预测策略与 HTCNN 架构（3.2–3.4、4.2 节，p.4–10）

- **三种区域预测策略（Direct / PostcodeAGG / SubRegionAGG）**：
  1. **Direct（策略 i）**：只用区域总功率聚合时间序列训练 **1 个模
     型**直接预测 SWIS 总发电；
  2. **PostcodeAGG（策略 ii，自下而上聚合）**：为 **101 个 postcode
     各训练 1 个独立模型（共 101 个模型）**，分别预测后再相加得到
     区域总预测（`LSTM.PostcodeAGG`、`TCN.PostcodeAGG` 等基线同名）；
     另有全局模型版本 `TCN.Global.PostcodeAGG`（一个全局网络在所有
     子区域的 postcode 序列上训练共享参数再汇总）。
  3. **SubRegionAGG（作者主打的层级子区域聚合）**：按前述 **20 个
     气象簇（sub-region）** 组织层级，**HTCNN A1 / A2 各对应 20 个
     模型**（Table 中 `Number of models = 20`），利用层级时间序列
     在不同聚合层级间的关联建模，再把子区域/邮编预测汇总成 SWIS
     总发电。
- **HTCNN 网络组件（3.2–3.3 节与 Appendix C）**：以**膨胀时序卷积
  网络（dilated TCN）**为构件，含 **1D 卷积与池化层**、**残差块
  （residual blocks，TCN block 内残差块数为调参项）**、层级间的**拼
  接层（concatenation layers）**与全连接输出；对比的基线有
  Seasonal Naive（SN）、SARIMA/SARIMAX、堆叠 LSTM（stacked LSTM +
  FC 头）、1D CNN 和 TCN（TCN 是 HTCNN 的基础构件，用于验证“层级”
  设计本身的增益）。

## 3. 训练配置、超参搜索与算力成本（4.3 节 p.10–11、Appendix C–D p.16–17）

- **数据切分与缩放（4.3 节 p.10）**：
  - **最后 36 天作为测试集（last 36 days for testing）**，其余全部
    数据用于训练；另从训练数据里划出一部分做验证集与超参数调优
    （测试期只有 **36 天**，不是长时段四季覆盖）；
  - 所有序列按**训练数据的均值和标准差（mean and std）**做 Z-score
    缩放（ scaler 只用训练统计量，这点规范）。
- **调参与训练策略（4.3 节 p.10）**：
  - **网格搜索（grid search）**穷举超参组合（Appendix C 调参范围含：
    epochs、batch size、learning rate、dropout rate、TCN filter size、
    number of filters、TCN block 内残差块数、卷积/池化层数、拼接层
    配置等——具体最优超参数值在 Appendix C 超参表里，若日后需要可
    用 `read --page 16` 再查）；
  - 损失函数 **MSE**，优化器 **Adam**；early stopping：验证损失连
    续 **50 个 epoch** 不降低则停止；SARIMA 用 `pmdarima` 包的
    `auto-arima` 定阶。
  - 框架：**TensorFlow 2.0 + Python**（不是 PyTorch！若要复现需用
    TF2 或重写为 PyTorch，属于移植成本）。
- **多种子与统计检验（4.3 节 p.11）**：所有深度模型用 **10 个不同
  随机种子训练 10 次**，报告 **10 次平均 nRMSE 及跨种子标准差
  （± std）**；采用 **Mann–Whitney U Test** 检验相对最佳基线差异的
  统计显著性，显著的在 nRMSE 后加 `*`。
- **算力机时（Appendix C/D，Table D.3，Nvidia A100 GPU）**：
  - 原文给各方法在 **Nvidia A100 GPU** 上的单模型训练时间（H:M）
    与模型数量表（例如 `LSTM.Direct` 为 `00:25`（25 分钟/模型）、
    1 个模型）；作者明确指出 **TCN 类方法比 LSTM 和 CNN 类方法的
    训练时间更长**，且层级/多子模型方法训练时间更长。
  - **总训练规模巨大**：HTCNN.A1/A2 在 SubRegionAGG 下要训 **20 个
    子模型**，再乘 **10 个随机种子 = 200 次正式训练**（PostcodeAGG
    基线更达 101 模型 × 10 seeds = 1010 次训练），这还不包括网格
    搜索寻优过程。在纯 CPU 上复现完全不具备现实可行性。

## 4. 评价指标公式与原文结果（4.3 节 p.11、第 5 节 p.11–12）

- **nRMSE 定义（式 4）**：
  `nRMSE_day = sqrt((1/n) Σ_{i=1}^{n} (f_i − y_i)²) / ((1/n) Σ_{i=1}^{n} y_i)`，
  其中 `n = 18`（白天 18 个小时点，剔除夜间），分母是**当日白天
  实测平均功率 `mean(y_day)`**（均值归一化）；然后**先逐日计算 18
  点的 nRMSE，再对整个测试期（36 天）的日 nRMSE 求算术平均**。
  - **双口径差异**：它既不是按装机容量归一化，也不是全池化 RMSE
    （是“日均值分母 + 日均指标平均”），与我方 `nrmse_cap_pct`
    （铭牌容量分母 + 105,083 样本池化 RMSE）**完全不同，数值不可直
    接对比**。
- **Skill Score（式 5）**：`SS = (1 − nRMSE_model / nRMSE_SN) × 100%`，
  其中参考模型 `nRMSE_SN` 是 **Seasonal Naive（SN，周期性持续法）**
  的 nRMSE——SN 即把**前一天同时段功率直接作为预测日同时段功率**
  （p.9 末–p.10 顶：`power generation of the previous day`）。在
  `D−1` 08:00 业务时点下，SN 对目标日白天大多数时刻同样依赖未发
  生的 `t−24h` 功率（**若要在 PVOD 合法复现 SN 指标须另作业务时点
  说明，不能直接拿 SN 作合法对照**）。
- **核心结果（第 5 节与 Table 片段，p.11–12）**：
  - **HTCNN A2（SubRegionAGG，20 个模型）**：nRMSE = **0.172
    （±0.006，即 17.2%，日均值分母口径）**，标有 `*`（相对最佳基
    线统计显著），SS = **40.28%**（最高 skill；正文一处四舍五入写
    40.2%）。
  - **HTCNN A1（SubRegionAGG，20 个模型）**：nRMSE = **0.177
    （±0.008）**，SS = **38.54%**。
  - **相对最佳基线的真实增益（4.3–5 节）**：最佳基线是
    **`TCN.PostcodeAGG`**。SubRegionAGG 策略相对全部基线把 nRMSE 降
    低 **3.8%–53.13%**，但相对这个最强基线：
    - **HTCNN A1 只降低 3.8%，而且统计上不显著（not statistically
      significant）**；
    - **HTCNN A2 降低 6.5%，具统计显著性（p.11–12 明写）**。
  - **启示**：它的性能优势主要体现为**空间分层/子区域聚合策略
    （把 101 个邮编按 20 个气象簇分层建模）优于直接单序列预测**，
    而不是网络架构本身对传统单序列 TCN 有巨大提升；将 101 个空间
    子序列汇总本身也是一种空间平滑红利。这与 Larson 2016 观察到的
    “两站聚合平滑严重超预测误差”的现象方向一致。

## 5. 局限性与对项目路线的最终建议

- **作者自述局限（5.1 节，p.15；可回 `read --page 15` 细看具体
  段落）**：通用层级策略在屋顶光伏空间分布不均、输入天气位置粗粒
  度上的限制，以及缺乏平滑后处理/后融合调优等问题；作者指出对输
  出做移动平均（moving average）平滑能降低预测方差，留作未来工
  作（p.15 局限段相关讨论）。
- **数据与可复现边界**：作者**无权限分享 Solar Analytics 数据**，
  也无官方源码链接，输入用的是商业/天气 API（Dark Sky 已于后来被
  Apple 收购并停止旧 API 服务的历史问题，新研究者现在连原 API 都
  难按原方式重取）。
- **路线建议（供用户拍板）**：
  - **不要把 HTCNN 放进 PVOD 单站日前主线**：输入天气无 GHI（换
    成 NWP GHI 后不再是原输入配置）、默认 lag-1d 功率在 `D−1` 08:00
    cutoff 下非法、指标为白天 18h 均值分母的日均 nRMSE，全不对口。
  - **也不必为它优先“另立区域案例”**：需自写 TF2/PyTorch 层级模
    型、20–101 个子模型 × 10 seeds 训练，测试期仅 36 天，且主要收
    益来自聚合而非网络结构；若以后要做区域光伏案例，直接用公开
    区域 NWP（如 DKASC 或公开的 Elia/AEMO 区域功率）配轻量全局
    模型更划算。
  - 文档同步状态（2026-12-28 复核）：`projects/pv_pvod_day_ahead/literature/README.md`
    与 `projects/pv_pvod_day_ahead/method_controls/screening_notes.md` 的 HTCNN 条目均已
    更正为“原文未提供官方代码链接，且声明数据因许可不可分享”；筛选笔记开头
    “有源码 SOTA”汇总句中的 HTCNN 也已移除。
