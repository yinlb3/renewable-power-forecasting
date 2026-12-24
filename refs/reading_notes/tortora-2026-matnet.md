# Tortora et al. (2026) — MATNet（含 PVOD zero-shot 实验的关键摘抄）

- **身份**：Tortora, M. et al. (2026). *MATNet: multi-level fusion
  transformer-based model for day-ahead PV generation forecasting*.
  Frontiers in Artificial Intelligence (2026). DOI
  `10.3389/frai.2026.1891798`（开放获取 OPEN ACCESS；本地 PDF 19 页，
  页脚页码 01–19 与 PDF 页序 `p.X` 一致，如 p.10 页脚 `10`）。
- **官方代码**：**有公开 GitHub 仓库**
  **`https://github.com/arco-group/MATNet`**（p.1 摘要下方与 p.10 脚
  注 1 两处明确给出）；本地尚未克隆，后续若启用先记录固定 commit
  与 license，只放本地忽略目录。
- **摘抄方法**：`paper_digest.py --profile deep` 证据包 + `read` 核
  对 p.3、5、10 原文与 `paper_reader.py find` 核对 p.6（未来天气代
  理声明）、p.15–16（跨站 zero-shot Tables 4–5）与式 (3)–(6)。
- **项目角色**：计划原列“第二顺位 SOTA（有源码、跨数据集适配）”。
  本次全文核对发现**两个改变其定位的重大事实**：(1) 原文主实验的
  未来天气**不是存档 NWP 预报，而是未来实测气象构造的代理输入**；
  (2) 它已经在 **PVOD `station00`（文中叫 Hebei）**上做了跨站
  **zero-shot** 测试（RMSE 0.0763），但同样是在完美未来气象代理下
  得到的。这两点直接决定它能否以及如何迁移到我们的合法 NWP 协议。

## 1. 最重要事实：未来天气支路是“真实气象代理”，不是 NWP 预报

- **三模态输入（4.1 节，p.6）**：模型接收三元组 `⟨pv, hw, fw⟩`：
  - `pv ∈ R^{w_back × 1}`：**历史 PV 功率**；
  - `hw ∈ R^{w_back × 33}`：**历史气象数据，33 个特征通道**；
  - `fw ∈ R^{w_ahead × 33}`：**未来气象协变量，33 个特征通道**（
    覆盖后续 24 小时）。
- **33 个气象特征从哪来（第 3 节 p.3、Table 1 p.5、3.2 节）**：气象
  数据来自 **OpenWeatherMap** 服务，辐照数据来自 **Solcast** 服务。
  Table 1 列了 Temperature、Pressure、Humidity、Dewpoint、Wind
  speed、Wind deg、Clouds all、Rain 1h、Weather description（分类
  天气编码，展开后凑足 33 维通道）以及 Solcast 的 DNI、DHI、GHI
  等多种辐照量。**这 33 维气象通道数量远超 PVOD 自带的 7 个 NWP
  列**。
- **作者自曝未用真实业务 NWP 预报（3.2 节末，PDF p.6 原句直录要
  点）**：
  - “However, historical operational forecasts for the 2010–2013
    period were not available from OpenWeatherMap or Solcast. **For
    this reason, we did not use true archived weather forecasts.
    Instead, we constructed forecast-like weather inputs from the
    corresponding future meteorological records.**”
  - 作者紧接着解释其性质：“This choice should be interpreted as a
    **controlled experimental proxy** rather than as a replacement
    for archived operational forecasts... **At the same time, it
    removes the forecast-model error** that would be [introduced
    otherwise].”
- **含义（实验复现必须牢记）**：
  - `fw`（未来天气支路）用的是**目标未来 24 h 对应的实际气象记录**
    （历史实况/再分析记录，如 DHI、DNI、GHI、云量等目标时刻真实发
    生的天气量）直接充当“未来天气输入”——相当于在**完美天气预
    报（oracle weather / 零 NWP 误差）**的理想条件下评估网络结构；
  - 作者自己也承认这样**消除了数值天气预报本身的误差**。所以原
    文所有精度（包括下面在 PVOD `station00` 上的 zero-shot
    RMSE=0.0763）都**不能当作“真实 NWP 驱动下的日前业务精度”解
    读**！
  - 若迁移到我方 `business_day_ahead` 协议，**绝不能用 PVOD 的 LMD
    实测气象去构造 `fw`**（那就是直接用未来真值预测未来，是严重
    数据泄漏！）；**必须只用 PVOD 的真实 WRF `nwp_*` 预报列**（7
    个 NWP 变量），并相应把 `fw`/`hw` 的通道数从 33 改为实际 NWP
    变量数（代码通道数需改嵌入卷积 `C_in`，不能留 33 空位硬填）。

## 2. 主数据集 Ausgrid 处理与切分（3.1、5.1 节，p.4–5、p.10）

- **任务对象（3.1 节 p.3–5，p.15 补充）**：Ausgrid “Solar home
  electricity dataset”（原始含 300 户住宅 PV 数据，p.3），本文选
  取 **26 个家庭（households）屋顶光伏**的聚合发电序列（p.15：
  `aggregated signal from 26 households with moderate capacity`）。
  - **不是单个大型地面电站**，是 26 户居民屋顶 PV 聚合（装机几十
    kWp 量级，比 PVOD 6.6–35 MW 电站小约 2–3 个数量级）。
- **时间分辨率重采样（3.1 节式 1，p.5）**：原始采样为 **30 min**，
  将相邻两个半小时电量相加映射为 **1 小时（hourly）发电量**
  `\tilde{x}_i(τ_k)`，再对 26 户按小时求和得聚合电量
  `\tilde{P}_{agg}(τ_k)`（另附录讨论过 30 min–6 h 采样间隔，本文主
  实验选 1 h 作权衡最优分辨率）。
- **功率归一化公式（3.1 节，p.5 公式，非 Min-Max！）**：
  `P(τ_k) = \tilde{P}_{agg}(τ_k) / Σ_{i=1}^N kWp_i` —— **直接用聚合
  发电功率除以所有户的总装机容量（kWp 之和）** 得到按装机归一化
  的比发电量（specific yield）。作者说这样“all values are scaled
  between 0 and 1”（指物理上界约 1，而非减去最小值除极差）。输出
  预测后用反归一化乘回容量还原 MW/kW（网络预测头配 sigmoid，自
  然约束输出非负且 ≤1，见 4.6 节）。
- **滑窗与窗口步数（3.1 节与 5.1 节）**：以固定步长滑动提取样本，
  输入历史窗口 `w_back = 24` 步，预测目标为未来 **`w_ahead = 24`
  步**的 24 h 序列（**1 步 = 1 小时**，所以是过去 24 h 对紧接未来
  24 h，连续紧挨滑窗，Figure 2 示）。
- **时间切分（5.1 节 p.10）**：
  - 训练 + 验证来源段：**2010-07-01 至 2012-06-30**（两年），按
    **80 : 20** 比例划分为训练集与验证集（未特别强调是否按时间
    切 80/20，但按标准数据加载习惯通常为前 80%/后 20%，复现时以
    官方代码 split 为准）；
  - **独立测试集**：**2012-07-01 至 2013-06-30（完整 1 年四季）**
    ——测试期长度覆盖全年，是其相对 CDG/HTCNN 测试期较短的优势。

## 3. 模型结构、固定超参与训练配置（第 4 节 p.6–9、5.1 节 p.10）

- **结构模块（multi-level fusion + soft-attention）**：
  - 三个支路各自经 **1D 卷积嵌入层**（kernel size = 3 捕获短期时
    序局部依赖，或 kernel size = 1 做跨属性特征映射投影到
    `d_model` 维）+ 位置编码；
  - 多个子编码器层：每层含**多头自注意力**（softmax(QKᵀ/√d_model)V）
    与不同层级之间的多模态联合融合/软注意力（soft-attention 在
    多级融合阶段动态调整 pv、hw、fw 贡献权重）；
  - **Dense Interpolation Layer（DIL，稠密插值层，4.4 节 p.8）**：
    受 NLP 插值算法启发，不采用 RNN 顺序隐状态传递，而是在自注意
    力隐状态序列 `s_t ∈ R^{d_model}` 之间通过学习的权重做插值映
    射，把长度 `m = step_in` 的隐状态序列转换为目标序列长度表示
    （`M` 为插值因子/维度参数）；
  - 预测头（4.6 节 p.9）：Dropout + 全连接 + **Sigmoid 激活** ——
    **硬性保证预测非负（≥0）且不超过 1**（物理约束直接内嵌进激活
    函数，无需事后 clip 上限），输出归一化功率序列再反归一化。
- **固定超参数（5.1 节 p.10，作者明确声明不做超参调优！）**：
  - 原文明写：`no hyperparameter tuning was performed for MATNet`
    （不做超参优化，理由是超参数据集特异、引用 No Free Lunch 定
    理与“默认超参通常已接近调参效果”的文献）——**这一点对我方
    非常友好：直接固定参数就不算偏离原文调参规则**；
  - `d_model = 512`；多头注意力头数 `h = 8`；子编码器层数 `L = 3`；
    DIL 插值因子 `M = w_back`（等于 24）；`w_back = 24`，
    `w_ahead = 24`。
- **训练配置（5.1 节 p.10）**：
  - 框架 **PyTorch**；硬件 **1 张 NVIDIA A100 GPU**；
  - **固定训练满 200 epochs**（原文写 “We trained all the models
    ... for 200 epochs”，没有写 early stopping 提前终止轮数！它
    做的是 **ReduceLROnPlateau 式学习率衰减**：“when learning
    stagnates, no improvement is seen for a patience number of
    epochs equal to 20 → reduce lr by a factor of **0.2**”（连续
    20 epochs 停滞则 lr × 0.2），最终**取验证集上表现最好的模型
    checkpoint** 到独立测试集评估）；
  - 损失 **MSE**；优化器 **Adam**，初始学习率 **`10⁻³`（0.001）**，
    `β1 = 0.9`、`β2 = 0.999`。
  - **CPU 机时警示**：由于固定跑满 200 epochs（而非 10–20 epochs
    就早停），在纯 CPU 上每折训练耗时 = **200 × 单 epoch 实测时
    间**，预算刚性很强。做 smoke 时必须按 200 epochs 预算评估是
    否可行（比如单 epoch CPU 3 分钟 → 单折 10 小时，87 折完全不
    可行；即便 d_model 从 512 改小也不是原配置了）。

## 4. 评价指标（5.2 节，式 3–6，p.10）

- **RMSE**（式 3）与 **MAE**（式 4）：直接在归一化后的功率（装机
  容量标幺 `P`）上计算（因此 RMSE 数值如 `0.0445` 代表装机容量的
  **4.45%** 标幺尺度）；
- **wMAPE**（式 5）：`wMAPE = Σ_{t=1}^n |y_t − ŷ_t| / Σ_{t=1}^n |y_t|`
  （总绝对误差除以总真值绝对值，避免逐点除零）；
- **MASE（式 6）**：`MASE = [(1/n) Σ_{t=1}^n |y_t − ŷ_t|] /
  [(1/(n−1)) Σ_{t=2}^n |y_t − y_{t−1}|]` —— **分母是真值序列相邻
  一阶差分的平均绝对值（naive 1-step 随机游走/持续基准的 MAE）**，
  MASE < 1 表示优于一步持续基准（文中主表用 MASE 作跨数据集比
  较的核心尺度无关指标，跨站 zero-shot 图 8 也用 MASE）。注意一
  阶差分基准按连续小时序列计算，跟 `t−24h` 日间持续基准不同。
- **原文是否含夜间时隙**：主预测是 24 h 的 24 个小时步（`w_ahead
  = 24`），未写按 `cosz` 过滤夜间；RMSE 对预测序列所有点求均方，
  **夜间零功率点大概率包含在内**（因此容量标幺 RMSE 数值会低于
  只算白天样本的 nRMSE_cap）。

## 5. 主实验结果与跨站 zero-shot 测试（Hebei = PVOD station00！）

- **Ausgrid 主测试结果（Table 2 与 p.10–11、p.16）**：在 2012-07 至
  2013-06 独立一年测试集上，MATNet 取得 **RMSE = 0.0445**、MAE =
  **0.0243**、wMAPE = **0.1672**、MASE = **0.4072**（表头四指标依
  次为 RMSE, MAE, wMAPE, MASE——对照 p.10–11 提取片段 `MATNet
  0.0445 0.0243 0.1672 0.4072`，与正文明确写的 RMSE 0.0445 和
  MASE 0.4072 顺序完全吻合！）。
  - 对比外部基线（如 NPTS MASE 1.6155、AutoARIMA 1.7075、Bayes
    BiLSTM MASE 0.6867 / RMSE 0.1262、LsSVR RMSE 0.1469），MATNet
    RMSE 相对 BayesBiLSTM 的 0.1262 下降 `(0.1262−0.0445)/0.1262
    ≈ 64.7%`（约 65%，与正文一致）。
  - **原文一处数字不一致提醒**：p.16 正文写“RMSE of 0.0445 and a
    MASE of 0.4072, corresponding to relative improvements of
    approximately **65% and 75%**, respectively, compared to ...
    Bayes BiLSTM”——若按 BayesBiLSTM 的 MASE 0.6867 算，降到
    0.4072 的相对降幅只有约 **40.7%** 而非 75%。引用时以 Table 2
    原始数值为准，不要引用这个“75%”的二手描述。
- **跨站零样本泛化实验（5.4.4 节，Tables 4–5，p.15–16）**：
  - 做法：**将在 Ausgrid（26 户家庭聚合、1 h 分辨率）上训练好
    的模型直接 zero-shot（不在目标站重新训练）** 应用到 5 个外
    部公开数据集，检验跨地点、跨装机规模、跨半球的迁移能力；
  - Table 4 外部 5 站之一 **Hebei**：
    - 来源引用 **`Yao et al. (2021)`（即 PVOD 原文！）**；
    - 经纬度 **38.047, 114.951**，装机 **6600 kWp**（6.6 MW），
      时段 **`08/16/18` 至 `06/13/19`**（2018-08-16 至 2019-06-13，
      正是 PVOD `station00` 的**北京时起始日期**，未像其他两篇那
      样写成 UTC 08-15）；
    - **结论：这里的 `Hebei` 数据集就是 PVOD 的 `station00`
      （不是 10 站聚合，坐标和容量与 station00 完全一致）**。
  - **Hebei 上的指标与运行条件（Table 5）**：
    - **MATNet 在 Hebei 上 RMSE = `0.0763`（容量标幺，即约 7.63%
      的容量尺度 RMSE）、MAE = `0.0438`（约 4.38% 容量标幺）**；
    - 同行其他 backbone 变体（对照 7 组 RMSE/MAE 列精确配对）：
      LSTM-based `0.0853 / 0.0495`；GRU-based `0.0857 / 0.0486`；
      BiGRU-based `0.0861 / 0.0492`；BiLSTM-based `0.0787 / 0.0454`；
      cDIL-based `0.1212 / 0.0763`；**MATNet w/o DIL `0.0785 /
      0.0445`**（AvgWins 最优次数占比行：MATNet 65%，w/o DIL 20%，
      LSTM 15%，其余 0%——说明 DIL 层带来一定增益但并非唯一主
      因，w/o DIL 版本在部分指标已很接近）。
  - **为什么 Hebei 的 0.0763 不能和我方 12.93% 直接比（四点）**：
    1. 它的未来天气 `fw` 是用 **OpenWeatherMap/Solcast 在未来时
       刻的真实气象记录构造的完美代理**（零 NWP 辐照误差）；我
       方用的是真实有误差且 lead 28–54 h 的 WRF NWP；
    2. 它按 **1 h 分辨率**预测并求 24 h 误差（夜间零功率点拉低
       均方根——若白天容量 RMSE 为 ~11%，在全天 24 点含夜间约
       半数零误差下整体 RMSE 就会降到 ~7.8% 量级，完全解释
       0.0763 的量级）；我方主指标只统计 `cosz > cos85°` 白天点；
    3. 它是 **zero-shot**（用澳大利亚 26 户居民聚合模型直接迁
       移），且 Ausgrid 原训练用的气象来自 OpenWeatherMap 坐标
       映射、与 PVOD 15 min 站本地 LMD 气候代表性存在差异；
    4. 外部站测试具体取了哪些时段子集（全时段滑窗还是末段测试
       段）正文 5.4.4 片段未单独写明，官方代码里才能确认。
    尽管如此，它给我们一个**有参考意义的先验信号**：在**未来
    天气足够准**的情况下，跨站泛化到 PVOD station00 的白天等效
    容量误差可达到约 10%–11% 量级——真正限制我们现实精度的最
    大因素之一确实是 **WRF NWP 辐照预报本身的误差**（这也呼应
    了 PTFNet 作者对 station08 的归因和 Larson 的 NWP 偏差讨论）。

## 6. 局限、作者展望与迁移路线建议

- **作者自述局限（第 6 节 Discussion/Conclusion 附近，p.17）**：
  - 模型在与 Ausgrid 差异更大（更大规模或更嘈杂、非精选住宅）
    的数据集上的泛化能力仍有限；缺测敏感性实验（5%–50% 特征掩
    蔽）虽显示比单模态基线更抗噪，作者仍计划未来加入专门的数
    据填补（imputation）策略；
  - 长期部署存在输入漂移（panel degradation 组件老化、电站重
    构、气象数据提供商变化），需定期监控漂移并重训；
  - 当前联合融合层对天气分支的权重分配还不够自适应——作者未
    来计划开发 **adaptive joint fusion layer**，在恶劣天气下动
    态加大对天气预测分支的权重、晴天贴合典型轮廓。
- **迁移到我方项目的建议（优先级重估）**：
  - **优点**：官方代码公开在 `github.com/arco-group/MATNet`；明
    确不做超参调优、全部默认超参正文齐全（`d_model=512, h=8,
    L=3, M=w_back, w_back=w_ahead=24`）；预测头 sigmoid 原生保证
    `[0,1]` 物理界；有跨年独立测试与在 PVOD `station00` 上的实
    验先例。
  - **致命门槛**：若按原文 33 维气象 + `fw` 走，在 PVOD 上根本没有
    对应的真实未来 NWP 字段（只能用 7 个 `nwp_*` 列替换并改通道
    数），改后未来分支容量和信息量都变了，结果必然低于原文
    oracle 天气成绩——所以**不能拿原论文的精度当预期锚点**。
  - **如果要做它，合法且诚实的两种模式**（需用户拍板并另立表）：
    1. **PVOD 真实 NWP 驱动的监督训练模式**：在 PVOD 上从头训
       （或按 80/10/10 时间顺序切分），`fw` 只用目标日真实
       `nwp_*` 预报（7 通道），历史 `hw` 用 cutoff 前合法可见的
       LMD，`pv` 用 cutoff 前已观测功率序列；预测 24 h（或 15 min
       96 步）后按统一 `cosz > cos85°` 筛选计算 `nrmse_cap_pct`。
       这是**完全合法的 NWP 驱动业务口径**，但属于跨数据集+改通
       道+改分辨率的深度适配版，且需先过 CPU 机时闸门（固定 200
       epochs 预算）。
    2. 若只想参照原论文在 Hebei 上跑通官方权重/官方训练脚本，那
       必须配 OpenWeatherMap/Solcast 历史气象作 `fw`，**其结果只
       能标注为“oracle weather / perfect weather proxy 参考列”，
       绝不放进合法业务日前对比表**——且外部气象历史下载还要面
       对 OpenWeatherMap 历史付费 API 与网络访问成本。
  - 相比下来，在我们纯 CPU + 免费公开 PVOD 数据 + 合法 NWP 口径
    的约束下，**MATNet 的实际推进难度不低于 Cross-Unet，而且存
    在原论文精度不可直接预期的风险**；它的“有官方源码”优势只有
    在官方仓库代码结构清晰、轻量好改输入通道且单 epoch CPU 机时
    实测达标时才成立。建议维持“备选/待机时与代码审查后再定”的
    位置，不排在 Larson、物理链收尾与轻量方法对齐之前。
