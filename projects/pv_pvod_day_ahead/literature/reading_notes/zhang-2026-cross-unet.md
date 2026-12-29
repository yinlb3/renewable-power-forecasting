# Zhang et al. (2026) — Cross-Unet（NC 论文 + 官方代码交叉摘抄）

- **身份**：Zhang, Y. et al. (2026). *Rethinking the use of deep learning
  methods for photovoltaic power forecasting*. Nature Communications,
  17:7613. DOI `10.1038/s41467-026-73817-3`（本地 PDF 20 页，`p.X` 为 PDF
  页序；正文 Methods 在 PDF p.14–17，与期刊页脚编号一致）。
- **官方仓库与本地快照**：
  - GitHub `https://github.com/ZjuMachine/PV-power`，本地快照
    `projects/pv_pvod_day_ahead/local_src/zju_pv_power/`（commit
    `bfd6bd5080ee33f2fff0395fd0c394c9ab8fcb2a`；只留本地不入 Git）。
  - 官方仓库根标 Apache-2.0，**但以下具体文件头部带 NVIDIA Proprietary
    专有许可声明**（禁止未经许可的复制/分发/修改）：
    `use_cross_unet.py`、`data_provider/data_loader.py` 等。我们的适配只
    能本地隔离运行，绝不把修改后的官方源码复制进本仓库 Git。
  - 官方数据与处理产物还在 HuggingFace 公开：
    `https://huggingface.co/datasets/yujiaA/AI-PVOD`；代码数据可用性见
    论文 PDF p.18（Data / Code availability）。
- **摘抄方法**：`paper_digest.py --profile deep` 证据包 + `read` 核对
  原文 p.17–18，并直接审查了本地 `use_cross_unet.py` 与
  `data_provider/data_loader.py` 的实际代码逻辑（代码与论文文字存在
  若干差异，下面逐条标明）。
- **项目角色**：当前后续深度领域基线候选第一顺位（Cross-Unet）；但
  含历史功率与 LMD 输入，**不能与 NWP-only 主表 7 模型直接混排排名**，
  且需先过防泄漏窗口审计与 CPU 机时闸门。

## 1. 论文站点与 PVOD 的精确映射（Table 1，PDF p.5）

Table 1 给出经纬度、容量与时段。2026-12-23 核对 Nature 官网正文原句
（Dataset background information 段）已直接给出站号答案：
> “For our experiments, we selected four representative PV stations
> (**originally labeled 0, 4, 7, and 8**), denoted as **S-1–S-4**...”

即原文明确写 S-1 至 S-4 就是 PVOD 原始站号 **0, 4, 7, 8**；该原句又与
本地 `metadata.csv` 经纬度、容量逐项比对一致，双重铁证确定如下：

| NC 编号 | 论文经纬度 / 额定功率 / 时段（15 min） | 对应 PVOD 站（metadata.csv） |
|---|---|---|
| S-1 | 114.95, 38.05，6.6 MW，2018/08/15–2019/06/13（302 天） | **station00**（114.95139, 38.04778，6.6 MW） |
| S-2 | 114.87, 39.52，20 MW，2018/06/30–2019/06/13（348 天） | **station04**（114.86767, 39.51550，20 MW） |
| S-3 | 113.64, 36.64，20 MW，2018/06/30–2019/06/13（348 天） | **station07**（113.64187, 36.64403，20 MW） |
| S-4 | 113.90, 36.71，20 MW，2018/06/30–2019/06/13（348 天） | **station08**（113.89999, 36.70761，20 MW） |
| Alice Springs | 133.87, -23.76，0.26 MW，2016/01/02–2019/11/12（1412 天） | 非 PVOD（DKA Solar Center 澳大利亚数据） |

- **时间起点细节（已最终核实，撤回早期“把 UTC 当本地时间用”猜测）**：
  Table 1 写的 `2018/08/15`（S-1）与 `2018/06/30`（S-2/S-3/S-4）恰好是
  PVOD 原始 CSV `date_time` 列（**UTC**）首日 `2018-08-15 16:00`、
  `2018-06-30 16:00`，即北京时 `2018-08-16 00:00`、`2018-07-01 00:00`。
  原因是 Table 1 按 UTC 日期标起始日，而官方 `Dataset_Custom` 实际读取
  的新列 **`Time` 已经是北京时间（UTC+8）**（与 PVOD `valid_bjt` 逐点
  匹配 corr=1.0、功率最大差 0.0，夜间清零时段正常），两者只是日期标签
  口径差一天，**并非把 UTC 当本地时间切片**。
- **S-2 冲突最终定案（2026-12-24 经纬度复核，铁证）**：`metadata.csv`
  与正文 `M0119`（原站号 0,4,7,8）确认论文里的 S-2 指 `station04`
  （Table 1 经纬度 `114.87, 39.52`），而官方 `full_dataset.zip` 里的
  `S-2.csv` 文件内自带 **`Location=station01`**、`Longitude=117.45722`、
  `Latitude=38.18306`，功率与 `station01` 一致——**S-2 底层数据装的是
  `station01`，却贴了 `station04` 的站址与组件元数据**（两者相距约
  270 km；其余 S-1→`station00`、S-3→`station07`、S-4→`station08` 均
  与 Table 1 吻合）。我方统一协议实验已改为直接读 PVOD parquet 按
  `valid_bjt` 对齐，不复用 S-2.csv 错配标签。
- **本地 `S-*.csv` 列结构（官方 `data_loader.py` 实证）**：`Dataset_Custom`
  读取的时间列名是 **`Time`**（UTC+8 北京时间，已核实），功率列名是
  **`power`**（KDASC.csv 则为 `Active_Power`）；而 `Dataset_Deployment`
  （AI 预报）读的是 **`Timestamp`（UTC）** 并按 `(issue_time, valid_time)`
  多级索引对齐起报。

## 2. 输入变量与通道结构（Table 1 p.5–6、p.18 + 加载器代码）

- **变量编号表（Table 1，p.5–6）**：
  - **0–5（6 个 NWP 预报通道）**：`nwp_globalirrad`(GHI)、
    `nwp_directirrad`(DNI)、`nwp_temperature`、`nwp_humidity`、
    `nwp_windspeed`、`nwp_winddirection`（**不含 NWP pressure**）；
  - **6–12（7 个历史电站通道）**：6=`lmd_totalirrad`、
    7=`lmd_diffuseirrad`、8=`lmd_temperature`、9=`lmd_pressure`、
    10=`lmd_winddirection`、11=`lmd_windspeed`、**12=`power`（历史实
    测 PV 功率）**；
  - **13**：向前看的太阳辐照（Class 2/3 为 Himawari-8 卫星 SWR，Class 4
    为 NVIDIA Earth-2 AI 天气预报辐照）。
- **数据集配置 Class（Table 1，p.5）**：
  - **Class 1**：S-1–S-4 + NWP，变量 **0–12（共 13 通道）**；这是我们
    在 PVOD 上做 NWP 驱动适配对应的原论文配置。
  - Class 2：S-1–S-4 + 卫星辐照，变量 6–13（含 12 号历史功率 + 6–11
    LMD + 13 号卫星辐照）；Class 3：Alice Springs + 卫星辐照；Class 4：
    S-1–S-4 + AI 预报辐照（变量 12、14 等编号以补充材料说明为准）。
- **加载器代码核实（`data_loader.py` 第 78–110 行，非 KDASC 分支）**：
  - `use_satell=False`（默认）时 `radiant_cols` 精确等于上面 6 个 NWP
    列，`his_cols` 精确等于 6 个 LMD 列 + `power`；因此默认输入确实是
    **6 路 NWP + 7 路历史 = 13 通道**（此前看到第 86 行单写 `SWR` 是
    `if self.use_satell:` 分支，非默认分支，已核实排除误报）。
  - `use_cross_unet.py` 默认 `useweather=True`、`use_satell=False`，
    当 `useweather=True` 时 `enc_in = dec_in = c_out =
    history_num + weather_features_num = 7 + 6 = 13`。
  - 论文同时提供**无未来天气的纯历史变体**（7 通道，用于消融隔离架
    构贡献，见论文 p.18 与 Fig.3）——但在纯历史变体里仍含历史功率。

## 3. 时间窗口与对齐方式（论文式 1–2、p.17 与加载器代码）

- **论文问题定义（p.4，式 1–2）**：对起报时点 `t`：
  - 无天气预报：`ŷ[t+1, t+tp] = Φ(Y[t-th, t], E[t-th, t])`（式 1）；
  - 含天气预报：`ŷ[t+1, t+tp] = Φ(Y[t-th, t], E[t-th, t], E[t+1, t+tp])`
    （式 2）。历史窗长 `th`、预测步数 `tp`；未来天气 `E` 的时间区间与
    **未来目标功率 `[t+1, t+tp]` 严格对齐**。
- **look-back 规则（p.17 Training configuration）**：
  - 预测步长 `tp < 96`（如 4 h=16 步、12 h=48 步）时，**look-back =
    96 步（24 h）**；
  - `tp >= 96`（如 1 天=96 步、4 天=384 步、7 天=672 步）时，
    **look-back 长度与预测窗长相等**（`pred_len=96` 对应 `seq_len=96`；
    官方代码 `if args.pred_len > 95: args.seq_len = args.pred_len` 一致）。
  - 注意论文 p.4 图注还提到业务示意“在 day T 的 00:00 UTC 用最新天
    气预报插值到场站并结合**过去 7 天（previous 7 days）电站数据**推
    断未来功率”，而 p.17 训练配置明确写训练样本 look-back 用 96 步
    或与预测窗等长——**两处表述不同，模型滑窗样本的实际历史长度以
    p.17 和代码 `seq_len` 为准**（7 天更可能是业务背景概述或外部数据
    聚合说明）。
- **加载器滑窗切片（`data_loader.py:188-218`，实证无错位泄漏的原
  设定）**：
  - 对样本起点索引 `s_begin`，`s_end = s_begin + seq_len`；
    `label_len = pred_len` 时 `r_begin = s_end - label_len`、
    `r_end = r_begin + label_len + pred_len`；未来天气切片是
    `seq_w = w_data[s_end : s_end + seq_len]`（**从 `s_end` 开始，长
    度取 `seq_len`**）。
  - 含义：当 `seq_len = pred_len`（如两者都是 96）时，`seq_w` 正好是
    未来 `pred_len` 步天气，目标未来段是紧接 `s_end` 之后的
    `pred_len` 步；当 `pred_len < seq_len`（如 `pred_len=16`）时，
    `label` 段占 `seq_y` 前一半，目标在 `[s_end, s_end+pred_len)`，
    `seq_w` 也从 `s_end` 起算，**原始连续窗口下历史功率与天气均截
    至 `s_end`，未来天气与目标对齐**。
  - 验证/测试边界（代码 109–110 行）：`border1s` 对 val/test 起始边
    界向左回退 `seq_len` 作历史上下文缓冲，标签本身只在各自集合内；
    `__len__ = len(data_x) - seq_len - seq_len + 1`（代码按两个
    `seq_len` 长度计窗口容量，不是 `seq_len + pred_len`）。
- **原文推理时刻 t 的业务含义（p.17–18 与 Eq.2）**：`t` 就是起报/
  签发时刻，预测紧接其后的 `[t+1, t+tp]`（业务流示例每日 00:00 UTC
  即北京 08:00 签发最新天气预报后预测）。
  - **NWP 起报与 lead 窗口已由正式完整补充材料 Note 2（补充 PDF p.3）
    核实闭环**：完整补充材料已归档在本地 `projects/pv_pvod_day_ahead/literature/supplementary/zhang2026_
    naturecomm_supplementary.pdf`（55,161,393 字节，26 页完整，提取文本
    在 `projects/pv_pvod_day_ahead/literature/text/zhang2026_naturecomm_supplementary.txt`；旧 `.part`
    残片与作废摘录 `zhang-2026-naturecomm-note2-excerpt.txt` 已于
    2026-12-24 清理移入系统回收站，勿再引用）。Note 2 确认：PVOD WRF-ARW v3.9.1 每日一次，用 ECMWF
    **12 UTC** 分发的 3h 间隔、0.125° 全球预报初始化，4 km 网格、45 层
    （顶 70 hPa），提取初始化后 **`+28 h` 至 `+54 h`**（窗口长 24 h）的
    15 min 预报；Supplementary Table 3 再次确认 `nwp_directirrad` 为
    **DNI（法向直射）**，`nwp_temperature` 为 **10-m** 干球气温（注：
    补充 Table 19 把温度写成了 2-m，与 Table 3 的 10-m 不一致，物理定
    义以 Yao 2021 和 Table 3 的 10-m 为准）。
  - **Note 2 对 4 h/12 h/1-day 与 4-day/7-day 的明确区分（关键引用
    依据）**：作者明写对 **4 h、12 h 和 1-day（含日前）** horizon，该
    固定 `+28..+54 h` 窗口**不会高估实际可用气象信息，甚至可能略低
    估**（`does not overestimate ... may even slightly underestimate`）；
    但对 **4-day 和 7-day** horizon，相当于假设 4–7 天后的天气预报有
    1–2 天 lead 的精度，**不现实**，因此 4d/7d 结果只能视为“理想化气
    象输入下的指示性上界（indicative upper bounds）”。**我方日前
    `business_day_ahead` 正好落在作者认可不虚高的 1-day 档**。
  - AI 气象源（Earth-2）则是每日 00:00 UTC 起报、8 天 horizon（正文
    p.10），其训练分支与 PVOD 自带 WRF NWP 无关。

## 4. 预处理、归一化（论文文字 vs 官方代码不一致！）

- **论文 Methods 文字（p.17 Data pre-processing）**：
  1. 短时缺测做**线性插值（linear interpolation）**；
  2. **夜间时段默认把功率赋值为 0**（原文举例 S-1 至 S-4 夜间如
     **21:00–05:00（Beijing Time, UTC+8）**；已核实 CSV 的 `Time` 列就是
     北京时，夜间清零时段与之正常对应）；
  3. **白天连续缺测超过 12 h**：用**前一天和后一天对应时刻的平均值**
     填补（`average the corresponding values from the preceding and
     following days`）——**这是跨全数据集离线填补，若直接对我们的
     测试折全表执行会引入未来/邻日实测信息**（填补发生在测试标签或
     历史输入特征上都会导致泄漏）；
  4. **Min-Max 归一化（论文 Eq.22）**：`X_norm = (X − X_min)/(X_max −
     X_min)`，`X_min`、`X_max` 取**整个训练集**（entire training set
     as the reference domain）的各变量最小/最大值。
- **官方代码实际实现（`data_loader.py:63-70, 114-175`）**：
  - 代码用的是 **sklearn `StandardScaler()`（Z-score 标准化，不是
    论文文字写的 Min-Max！）**：`self.scaler` 对 `his_cols`（7 列含功
    率）在训练区间 `0:num_train` 上 `fit` 后 transform 全部；
    `self.scaler2` 对 `weather_data`（NWP 列）同样只在训练段 `fit`
    再 transform 全部（训练段拟合、验证测试复用， scaler 本身不跨
    训练集泄漏，与论文用训练统计量的精神一致，但**归一化公式与论文
    文字不同**）；`use_cross_unet.py` 设 `args.scaling=True` 开启该
    分支，输出后处理 `inverse=True` 配合 `StandardScaler` 的逆变换。
  - **迁移原则**：按统一协议适配时应在报告中选定并固定一种写明来源
    （若跟随官方代码运行，用训练折拟合的 StandardScaler 并在 summary 记
    为 `standard_scaler_train_fit (code default; paper text says
    Min-Max)`；若按论文文字复现则 Min-Max 但改由训练折 fit，均不得
    用含测试期的全局 scaler）。同时，测试期缺测填补必须只用当时点
    前已知数据或严格限制在训练数据准备阶段，**绝不能在测试标签 `y`
    上用前后日功率均值填补**（我方主协议直接保留有限真值样本框、
    不填补测试标签）。

## 5. 模型结构、超参、训练预算与算力

- **架构（Methods p.14–17，`use_cross_unet.py:228-267`）**：
  - 多尺度编码器-解码器（Transformer 类 U-Net 结构）：包含 Patch 嵌
    入（式 3 补丁数 `N = (L − p)/s + 1`、式 4 正弦位置编码 + 可学习
    相对位置编码）、**P-Corr 模块**（非线性投影生成通道相关矩阵
    `M` 并 Softmax，式 10–11，做通道依赖建模）、**MC Encoder**、
    **MA Bottleneck（多头注意力瓶颈）**、**MC Decoder**（层级交叉
    注意力解码融合历史功率、LMD 与未来天气），并用 U-Net 式跳跃连
    接聚合多尺度时间特征；输出经非线性投影预测功率（`inverse=True`
    反归一化）。
  - `use_cross_unet.py` 实际固定超参：`d_model=256`、`e_layers=3`、
    `d_layers = e_layers + 1 = 4`、`d_ff=512`、`n_heads=4`、`d_ff`
    与默认不同处以此脚本为准；`learning_rate=0.0001`（1e-4）、
    `batch_size=128`（131 行默认）、`train_epochs=100`、
    `patience=10`、`stride=4`（仅写入 `model_id` 日志标签，未传给
    数据加载器；loader 实际 `s_begin=index` 即训练滑窗步长 1）、
    `seg_len` 按 `pred_len` 分档（`pred_len` 为 16/48 时 12；96/384
    时 24；672 时 48）。模型实际分段宽度用 `seg_len`（`models/
    Cross_Unet.py` 中 `PatchEmbedding` 与编码器均取 `seg_len`，96 步
    预测时 `seg_len=24`），`patch_len`（argparse 默认 16）未在
    `Cross_Unet.py` 中被读取、只出现在日志标签里；`fc_dropout=0.0`、
    `head_dropout=0`、`revin=1`。
- **训练配置（论文 p.17–18 Baseline method 末 + Training config）**：
  - 所有 DL 模型保留各自原论文核心网络参数，共用相同数据构造、
    look-back 与 80/10/10 切分；
  - 优化器 **Adam**，最多 **100 epochs**，**early stopping patience =
    10**（验证集损失连续 10 个 epoch 不下降则停止，保留验证集最优
    checkpoint 用于最终测试）；
  - 硬件：**NVIDIA A100 GPU**（p.18 原句 `All models are trained on
    an NVIDIA A100 GPU`），固定随机种子。
  - **超参分析 Supplementary Note 10（补充 PDF p.22–23）已核实**：
    作者在 Alice Springs 数据集上做单变量分析——(1) 输入窗长：`tp <
    96` 用 96 步、`tp >= 96` 与预测窗等长的规则经实验确认合理（理由：
    光伏有日周期，且超过 1 天时前瞻辐照与功率强相关，等长对齐提供
    “干净、低噪声”输入通道）；(2) **Encoder 层数：4 层 encoder 在
    96（1 天）和 672（7 天）horizon 上效果最好，优于 3 层；但正文与
    主表故意用 `e_layers = 3`，作者明写原因是为了与 Transformer 等
    对比模型的参数量保持一致（`ensure parameter consistency with
    other models`）**。这解释了为何代码写死 `args.e_layers = 3`——
    我们复现主模型口径时用 3 层（与原文主表一致），若想测试 4 层只
    能作为明确标注的变体另列。
- **官方脚本地雷**：
  - `use_cross_unet.py:15` 硬编码 `os.environ["CUDA_VISIBLE_DEVICES"]
    ='0'`，直接运行会启用 GPU 违反项目规则；必须在 import torch 之前
    由外层入口强制设 `CUDA_VISIBLE_DEVICES=""`（环境变量传入）并核
    验 torch 张量全在 CPU。
  - 部分源文件带 NVIDIA Proprietary 许可头（见文首），严禁将修改版
    拷入公开仓库。

## 6. 切分、评估指标与主要结果（原论文口径）

- **切分（p.18）**：样本**按时间顺序（chronological order）**划分
  **80% 训练、10% 验证、10% 测试**（代码 `int(len*0.8)` 和
  `int(len*0.1)` 一致，剩余为验证集）。**原论文不是按 87 个月折滚
  动重训，也不是统一 16 h embargo 截点**。
- **评估指标（p.17–18，式 23–25）**：**MAE**（式 23）、**MSE**（式 24，
  不是 RMSE！作者主表列 MSE 和 MAE）与决定系数 **R²**（式 25，
  `1 − Σ(y − ŷ)² / Σ(y − ȳ)²`，`ȳ` 为真值均值）。在滑动窗样本或各
  预测窗口内计算（图注写明 `R², MAE and MSE` 分别对应 4 h、12 h、1 d、
  4 d、7 d 预测窗），**不报告容量归一化 nRMSE_cap**。
- **原文主要结果（p.8–13，均为 R² 范围，跨站/跨组合）**：
  - 有 NWP 或 AI 预报输入时：4 h horizon 的 R² 约 **0.891–0.914**
    （NWP 配置跨站/结果范围），12 h **0.871–0.905**，1 d **0.860–
    0.900**，4 d **0.853–0.899**，7 d **0.853–0.898**（p.8 正文）；
  - Discussion（p.13）综述范围：业务 NWP 下 Cross-Unet 在 4 h 达
    R²≈**0.89–0.91**、7 d（理想化 7 d NWP）达 **0.85–0.89**；AI 天
    气预报下 4 h **0.88–0.93**、7 d **0.82–0.87**；卫星观测辐照作前
    瞻输入时接近性能上界（4 h R² **0.92–0.95**，7 d **0.90–0.94**）。
  - 消融要点：加入解码器与通道注意力比纯 encoder-head 版本（如改造
    PatchTST）提升明显；NWP 输入比纯历史输入的 R² 显著提高（文中举
    例 S-1 上 R² 范围从 0.88–0.91 提升到 0.94–0.95 是指向特定高精
    度辐照/卫星输入对比时的描述，引用时须指明对应图与配置，不要混
    作 NWP 配置普通值）。
  - **模型规模与 NWP 细指标（Nature 官网正文直接核实，无需补充材料
    PDF）**：官网正文 `Overall comparison with baseline models` 段明写
    Cross-Unet 参数量仅 **5.85–5.90 M**（各预测窗几乎恒定，为
    Cross-Former 11.10 M 的 **52.7%**，小于 iTransformer 26.56 M 与
    PatchTST 14.94 M）；7-day horizon 下 FLOPs 为 **1055 M**（对比
    Cross-Former 2145 M、Transformer 4108 M、Time-Mixer 36,753 M）。
    在 NWP（Class 1）数据上，Cross-Unet 在 **20 个站-预测窗组合中的
    17 个** MAE 优于最强基线（改善 **0.4%–10.1%**），MSE 也在 **17/20**
    上更低（降幅 **2.6%–12.3%**）。`Dataset configuration` 节还明确
    指出：PVOD 原 NWP 数据对**超过 2 天**的预测窗会**高估预报技巧**
    （`for forecast windows longer than two days, the dataset
    construction tends to overestimate the forecast skill`）——所以
    我们若只用其中 28–54 h 日前窗口做 Class 1 适配，窗口本身处于相对
    合理范围，但不可照搬它的 4–7 天长窗结论（Note 2 已证实 4–7 天为
    理想化上界）。

  - **Supplementary Table 8（补充 PDF p.9）正式核实：NWP（Class 1）
    1-day（96 步）档逐站明细**（表头三组数为 `R² / MSE / MAE`，原文
    标粗第一名、下划线第二名；表体只抽数值，下面对照正文确认）：

    | NC 站（PVOD 站） | Cross-Unet R² / MSE / MAE | 最接近的对比基线（同档） |
    |---|---|---|
    | S-1（station00，6.6 MW） | **0.894 / 0.175 / 0.222** | Cross-Former 0.893/0.176/0.223；Patch-MLP R² 0.852 |
    | S-2（station04，20 MW） | **0.860 / 0.186 / 0.248** | Transformer 0.856/0.192/0.248（R² 0.856）；Cross-Former 0.848 |
    | S-3（station07，20 MW） | **0.866 / 0.230 / 0.243** | Transformer R² 0.864（MAE 0.277）；Cross-Former 0.862/0.238/0.244 |
    | S-4（station08，20 MW） | **0.900 / 0.145 / 0.197** | Cross-Former 0.895/0.152/0.211；Transformer 0.874 |

    可见在 NWP 输入的 **1-day 档**，Cross-Unet 虽四站 R² 都第一（或并
    列最高档），但**在 S-1/S-2/S-3 上对强基线（Cross-Former、
    Transformer）的领先幅度非常小**（R² 只差 **0.001–0.004**、MAE
    差 **0.000–0.001** 表内单位！例如 S-3 MAE 0.243 vs Cross-Former
    0.244，S-2 MAE 0.248 与 Transformer 0.248 处于同一量级），只有 S-4
    优势较明显——真正大幅领先的是对 iTransformer / PatchTST 等部分
    弱基线（这解释了正文说“17 of 20 cases”改善：在约 1/5–1/4 的站-
    窗组合里它并未赢最强基线）。

  - **重要自洽性核查：表里的 MAE/MSE 不是物理 MW 原值（论文 Table
    18 单位标注误导）**：
    - 补充 Table 18 把 `MAE` 单位标为 `MW`、`MSE` 标为 `MW²`，但用
      恒等式 `Var(y) = MSE / (1 − R²)` 对上面四站 1-day 数据反推方
      差：S-1 为 `0.175/0.106 = 1.65`、S-2 为 `0.186/0.140 = 1.33`、
      S-3 为 `0.230/0.134 = 1.72`、S-4 为 `0.145/0.100 = 1.45`（标准差
      全在 **1.15–1.31** 附近）——**6.6 MW 站与 20 MW 站的功率方差
      不可能几乎相同**（若 MSE 单位真是 MW²，20 MW 站 RMSE=√0.186=
      0.43 MW 对应 R² 却有 0.86，意味着该站功率标准差只有 1.15 MW，
      而白天 20 MW 电站的实际功率波动标准差远大于此）；
    - **结论**：表中的 MSE 与 MAE 是**归一化尺度上的误差数值，未反
      归一化回物理 MW**，而 `R²` 对线性缩放不变、可跨尺度正常比较。
      并且反推出的归一化方差在 **1.33–1.72**（接近 1 且略大），更符
      合 **`StandardScaler`（Z-score）尺度下测试段方差略大于训练段
      方差**的特征，而不是 Min-Max `[0,1]` 尺度（光伏 [0,1] 功率分
      布方差通常只有约 0.02–0.05）——这用数学自洽性佐证了前面代
      码审查发现的 `data_loader.py` 使用 **`StandardScaler`** 而论文
      /补充材料文字写 Min-Max 的差异！**引用 Table 8 时只引用 R²
      尺度无关值，MSE/MAE 只可写“归一化尺度值（非 MW 原值）”。**
    - 补充 Table 19 列出的输入变量物理范围（标注原始范围）：NWP GHI
      `[0,964]`、DNI `[0,910]` W/m²、气温 `[-17,41]`°C、湿度
      `[4.6,100]`%、风速 `[0.05,19.66]` m/s；LMD 实测总辐照 `[0,1838]`、
      散射 `[0,1122]` W/m²、实测气温 `[-23.9,37.7]`°C、实测气压
      `[867,1043]` hPa；**功率 `Y` 范围 `[0, 26.7]` MW**（26.7 MW 正
      对应 PVOD `station04` 那批超 20 MW 铭牌的异常高值，见 S-2）。

## 7. 迁移到我方统一协议的硬约束（复现前必读）

1. **输入口径不可混主表**：Class 1 含 **7 路历史（历史功率 + LMD 实
   测气象）+ 6 路未来 NWP**。主表 7 模型与 AnEn/Larson 都不用历史功
   率/LMD（NWP-only）。Cross-Unet 必须放进**单独的“含历史观测输入
   领域深度模型”对比表/子协议**，并在表头标清输入信息差异。
2. **历史窗口必须在 `D−1` 08:00 BJT 截断（防 t−24h 泄漏）**：
   - 原文连续滑窗是 `[t−seq_len, t) 历史 → [t, t+pred_len) 目标`，
     其 `t` 对应预测目标紧前起点。我方业务要求 `t_cut = D−1` 08:00
     BJT 预测 `D` 日 00:00–24:00（目标 96 步），中间有 **16 h（64
     步）间隔**。
   - 合法对齐：历史编码器输入严格取 **`[D−2 08:00, D−1 08:00]` 共
     96 步**（功率 + LMD），未来天气解码支路对齐 **`D` 日
     `[00:00, 24:00]` 共 96 步**（PVOD WRF NWP，lead 28–52 h），解
     码器直接输出这 96 步目标日功率，再按 `cosz > cos(85°)` 取白天
     样本对齐 **105,083** 样本框。若硬套官方 `Dataset_Custom` 原窗
     口，会把 `D−1` 白天未观测功率包进输入或预测错时段。
   - 注意 `data_loader.py` 中 `seq_w` 长度写死取 `self.seq_len` 而
     非 `self.pred_len`（第 193 行 `w_end = s_end + self.seq_len`），
     若目标窗长与 `seq_len` 不同需在适配加载器中显式按目标窗口切
     `seq_w`，并写哨兵测试验证改动 `t_cut` 之后的历史功率不会影响
     输出。
3. **算力闸门（纯 CPU ≤8 线程禁 CUDA）**：原文用 A100 训练最多
   100 epochs。本机此前 PatchTST 单站 CPU 1 epoch 实测 20.1 min；
   Cross-Unet 参数更大（d_model=256、4 层解码 + 3 层编码），**87 折
   原版训练在 CPU 上不可行**。必须先做 1 折 1 epoch 试运行实测耗时，
   超预算就走独立少重训案例（如时间顺序 80/10/10 单次训练并只与相
   同训练预算基线比），不强行运行 87 折。

## 8. 统一协议适配与“历史输入贡献”原因排查记录（2026-12-23，阶段性）

> 本节为本地诊断与假设记录，区分【已核实事实】【消融证据】【待确认假设】，
> 不作为最终论文结论；正式指标以 `projects/pv_pvod_day_ahead/reports/cross_unet_business_day_ahead/`
> 87 折汇总为准。

### 8.1 已排除的代码/输入实现错误（不是误差的来源）

- **输出通道与标签对齐正确**：`x = cat([w_enc(6), x_enc(7)], -1)` 最后一通道
  为 `power`，取 `[:, :, -1]` 与官方 `exp_main.py`（`features='S'` 时
  `f_dim=-1`）一致；反归一化用 `sh.scale_[-1]`（`power` 为 `HIS_COLS` 末列），
  结果裁剪到 `[0, cap_mw]`。已完成折与主表按 `(station, valid_bjt)` 一对一
  merge 行数、`y`、`cap_mw` 完全一致，无 NaN。
- **`x_mark_dec` 传零无害**：`models/Cross_Unet.py` 的 `forecast` 函数体
  未使用 `x_mark_dec`，仅使用可学习位置参数 `enc_pos_embedding` 和
  `dec_pos_embedding`。
- **未来目标日 NWP 未被 cutoff 过滤掉**：正式训练脚本 `cu_full_train.py`
  中目标日 NWP `w` 从完整表 reindex 目标日 `t_grid`（并断言非 NaN）。
  （注：临时 probe 脚本曾误用 `<t0` 过滤后的 `sub` 取未来 NWP 导致全填夜间
  均值，该 probe 结果作废；正式 68 折与 48h 试运行无此问题。）
- **训练窗数量未因缺测异常减少**：`station00` 原始数据起于 2018-08-16 BJT，
  第 0 折 cutoff 前仅 46 天，`fit+val` 窗口约 3,970 个占理论可滑窗约 92%，
  属正常边界截断。
- **`c_out=13`、`features='S'`、`seg_len=24`** 均与 `use_cross_unet.py`
  一致；100 epochs、patience=10、lr=1e-4、batch=128 满预算未打折。

### 8.2 关键模型机制与论文/代码出入【已核实事实】

1. **通道相关锚点硬编码耦合**：`forward` 第 118 行强制取
   `x_enc[:, :, -1:]`（历史功率）作为 `corr[:, :-1, -1]` 相关矩阵的基准列。
   若**只把历史功率单列清零**（`no_power`），`torch.corrcoef` 对该常数列
   得 NaN，经官方 `nan_to_num(0)` 后整张 `corr` 先验矩阵退化为常数输入的
   投影，导致 `no_power` 大幅下降。因此 `no_power` 的掉分主要是**结构耦合
   伪影**，不能解读为“历史功率本身贡献很大”。
2. **历史 NWP 支路（`seq_w_nwp_hist`）不单独起作用**：在 `x_enc` 全部置零时，
   保留或清零 `seq_w_nwp_hist` 两种设置（`no_hist_obs` 与
   `no_history_at_all`）的预测误差与最佳 epoch 完全相同。该支路只进 `corr`
   不进主映射 `x`。
3. **Decoder 初始输入不含未来数值，按 6h patch 线性展开**：`decoder` 的
   query 仅为可学习的 `dec_pos_embedding`（`[B, 13, 4, d_model]`），`w_enc`
   只从 encoder 经 cross-attention 进入解码器，每段由
   `Linear(d_model, seg_len=24)` 一次投影出 24 个时间步。模型结构偏向
   6 小时块级曲线重构，而非逐 15min 细粒度 NWP→功率映射。
4. **官方原论文消融设计的缺口**：原文 Fig.3 消融是 `useweather=False`
   （去掉整个未来天气 `w_enc`），从未做过“保留未来 NWP 前提下单独去掉
   历史功率/历史 LMD”的对照；只能证明 NWP 重要，未单独证明历史观测的
   边际贡献。
5. **原文 Table 8 `R²≈0.89` 是含夜间全时段口径**：用 `Var_norm=MSE/(1-R²)`
   反推并与 PVOD 训练段 80% 拟合 `StandardScaler` 下测试段全时段方差对比，
   四站分别约 1.60/1.32/1.70/1.43（原文 1.65/1.33/1.72/1.45），高度吻合。
   折算白天 nRMSE_cap 后原文水平约 **10%–15.6%**（S-1≈10.2–10.9%、S-2 按真实
   CSV 即 station01 尺度≈15.6%、S-3≈12.4–13.3%、S-4≈11.0–11.4%），而非白天
   口径下的 6%–8%。原文对手为 Cross-Former/Transformer 等深度网络，R² 领先
   仅 0.001–0.004，未与 LightGBM 或当刻线性模型对比。

### 8.3 去历史输入消融证据（已落盘 3 折，未完成全量，不作最终结论）

相同业务窗口（历史 cutoff 前 24h、目标日 `D` 全天）、同 seed 20261222、
同 100/10 原版早停预算，训练与测试一致置零对应输入通道：

| 折 | full (%) | no_power (%) | no_hist_obs 去全部历史实测 (%) | 同折 lgbm_full (%) |
|---|---|---|---|---|
| station00_2018-10 | 12.11 | 16.22 | **10.41**（比 full 好 1.70 pp） | 8.92 |
| station00_2019-02 | 9.75 | 11.17 | **13.08**（比 full 差 3.33 pp） | 12.92 |
| station01_2019-01 | 16.90 | 16.92 | **15.68**（比 full 好 1.21 pp） | 14.90 |
| **3 折合并样本（n=3,432）** | **13.19** | 15.05 | **13.10**（比 full 好 0.09 pp） | **12.33** |

- 观察：去掉全部历史实测观测后，合并 nRMSE 非但没升高，反而与完整输入
  基本持平（差 −0.09 pp，方向略好），且分折方向剧烈波动（两升一降）。
  **初步支持“历史观测支路在该业务窗口下边际贡献极弱、且跨样本不稳定”。**
- 样本量限制：目前仅 3 折（2 个站），差值 0.09 pp 远小于单折波动，尚不足
  以判定统计显著为负；需更多折确认，但“贡献很小”的方向已较明确。

### 8.4 对“为什么在我们这不如 baseline”的原因判断（按可信度排序）

1. **口径与基准本身被高估（证据最强）**：原文 SOTA 是含夜间 R² 口径下相对
   其他深度网络微弱领先（R² 差 0.001–0.004），折算成白天 nRMSE 本身就是
   10%–16% 水平；而 NWP-only 的 `lgbm_full`（全表 12.93%）与 `linear_sw_cosz`
   在业务日前下本来就是极强基线。论文从未证明跨模型族优于树模型。
2. **业务 16h 间隔与逐位置拼接结构不匹配（有机制与现象支持，但未单证）**：
   官方窗口历史与目标起点差 24h（槽 t 同钟点），我们因 cutoff `D-1 08:00`
   与自然日目标约束差 40h，导致槽 t 的历史与目标 NWP 错开 16h 钟点，
   与模型“同位置拼接 + P-Corr 同钟点参照”的隐含先验冲突。这可能解释为何
   历史支路在 16h 间隔下边际贡献趋近于 0。**但注意反例**：48h 相位对齐
   试运行 fold 0 测试 nRMSE 反而为 15.61%（高于 40h 版的 12.11%），故“相位
   错位是唯一根因”不成立，只能说错相位削弱了历史支路的可用性。
3. **训练相位分布与测试午夜单相位不一致（1 折证据支持，待多折验证）**：
   训练 stride=1 目标起点覆盖全部 96 种 15min 相位，测试仅取 `D 00:00`
   起点。`dec_pos_embedding` 依赖位置索引，训练与测试位置-内容条件分布
   不同。fold 0 单独改为“训练也只用午夜对齐目标窗”（`n_fit=37`）时 nRMSE
   由 12.11% 降至 10.81%（改善 1.30 pp，但仍高于该折 `lgbm_full` 8.92%，
   且样本仅 1 折）。提示相位对齐可能有帮助，但不是追平 LightGBM 的答案。
4. **短历史滚动训练与深度模型样本需求不匹配（有分月证据）**：原文 80%
   连续训练（约 240 天）且测固定末端 10%；我们按月滚动重训，早期仅 30–60
   天历史，68 折分月看 CU 最弱的正是 8–10 月短历史段（19.75%/20.89%/
   16.53%），11 月后差距缩小。
5. **结构时间粒度与 loss 口径**：模型按 6h patch 线性展开输出、loss 对
   含夜间全 96 步统一 MSE，而评估只在白天行算 nRMSE_cap；当刻逐时刻映射
   占主导的任务中，逐行训练的 LightGBM 归纳偏置更贴合。


### 8.5 对上述原因假设的自我质疑与修正（2026-12-23 补）

- **撤回/降级“40h 槽位相位错位是唯一根因”**：48h 同钟点相位对齐试运行 fold 0
  测试 nRMSE 反而为 15.61%（高于 40h 版 12.11%），反例直接削弱该因果链；
  且模型拼接与注意力层为可学习权重，代码并无“同位置必须同钟点”的硬约束，
  训练测试同偏移下模型可学固定滞后映射。40h 偏移不再是可靠归因。
- **撤回“训练任意相位 vs 测试午夜相位”作为已证实原因**：唯一支持证据
  `gap40_midnight`（fold 0 为 10.81%）只用 `n_fit=37` 个训练样本且训练满
  100 epochs 未早停（约 100 次梯度更新），而常规 stride=1 组为 3,591 样本、
  17 epochs（约 476 次更新），样本量、每 epoch 批次数与总更新步数均未控制，
  属混淆变量实验，不能归因于相位。
- **“原文 R² 口径差异”不能解释全部差距**：折算白天 nRMSE 隐含夜间误差≈0
  假设，且原文测试段（末尾 10%）与全年滚动测试季节不同；折算后原文等效
  白天 RMSE 仍略低于我们部分折。成立的部分仅是“原文从未对比 LightGBM、
  对深度对手领先极小”。
- **短训练历史部分成立，但需分层修正**：73 折同样本（n=88,685）按
  `n_train_days` 分层：
  - `<120 天`（26 折）：CU 16.60%，lgbm_full 14.41%，linear_sw_cosz 15.11%
    （短历史段 CU 明显失效并拉低总均值）；
  - `120–250 天`（31 折）：CU 13.41%，lgbm_full 12.83%，linear_sw_cosz 14.01%
    （CU 已明显赢线性，只比 lgbm_full 差 0.58 pp）；
  - `>=250 天`（16 折）：CU 13.95%，lgbm_full 12.90%，linear_sw_cosz 15.51%
    （CU 稳定赢线性，比 lgbm_full 差约 1.05 pp）。
  结论修正：CU 并非普遍打不过简单线性，“不如线性”主要是短历史段拉低均值
  的表象；但长历史段仍落后 `lgbm_full` 约 0.6–1.0 pp。
- **被遗漏的关键信息不对称（73 折同一样本铁证）**：`lgbm_full` 输入 14 个
  当刻特征，含 McClear 晴空指数 `cs_index`、太阳天顶角 `cosz` 等强物理
  先验；Cross-Unet 输入只有官方 6 路裸 NWP + 历史 LMD/功率，无 `cs_index`
  且 `x_mark_dec` 不被模型读取。73 折同样本 nRMSE：Cross-Unet **14.83%**，
  同样只喂裸 NWP 辐照的 `lgbm_swdown`（仅 GHI 1 个特征）为 **15.23%**
  （CU 反而赢了 0.40 pp）；`lgbm_phys`（GHI+cosz）14.04%；`lgbm_full`（14
  特征含晴空指数）13.47%。因此 CU 并非在同信息输入下输给 LightGBM，主要
  输给的是“多了晴空指数等物理特征”的主模型。


---

## 9. 作者信息、审稿档案与全量核查总入口（2026-12-24 定稿，下次直接读，勿重查）

> 本节及本地 `projects/pv_pvod_day_ahead/cross_unet_review_pack/work/audit_master.json` 已固化全部核查
> 结论与佐证 URL。**下次讨论本文漏洞、作者身份、审稿过程、S-2 错配、DM
> 检验或去历史疑惑，直接读 `projects/pv_pvod_day_ahead/cross_unet_review_pack/work/audit_master.json`
> 或第 9.2 节列出的 Word，无需重新联网查作者/专利/审稿人，无需重读 PDF。**
> 注意：`projects/pv_pvod_day_ahead/cross_unet_review_pack/` 含出版社原文分段与逐句译文，已加入
> `.gitignore`，只留本地供专家核查，**绝不提交或推送到公开 Git**。

### 9.1 作者信息（含中文名核实结果与存档 URL）

- **论文与单位**：Zhang, Y., Zhang, Y., Dai, Z. & Zhang, R. *Rethinking
  the use of deep learning methods for photovoltaic power forecasting*.
  **Nature Communications (2026) 17:7613**，DOI `10.1038/s41467-026-73817-3`
  （本地 PDF 页脚实测 `Nature Communications | (2026) 17:7613`）。四位
  作者第一单位均为 **`NVIDIA Corporation, Beijing, China`**（M0022，官
  网 Aff1 同），通讯作者 Yuzhou Zhang，邮箱 **`yuzhouz@nvidia.com`**。
- **Yujia Zhang（一作）**：汉字姓名**未查到可靠公开来源，不猜测**（注意
  排除浙大控制学院 2020 级张宇嘉：公开专访证实她赴港大直博做 3D 视觉，专
  访链接 `https://mp.weixin.qq.com/s/rjh6CrZo0YW7ylIBFK9FPg`（2024-10-10），
  与本文无关；Scilit 同名主页有合并噪音）。分工负责 conceptualization、
  data curation、formal analysis、software 等（M0899）。
- **Yuzhou Zhang（二作、通讯）**：汉字姓名**未查到可靠来源，不猜测**。
  邮箱 `yuzhouz@nvidia.com`。
- **Zhixiang Dai = 戴志翔（三作）**：已核实中文名，公开资料职务为 NVIDIA
  解决方案架构师（Earth-2 / 气象 AI 方向）。佐证 URL（已存档）：
  - `https://cse.sysu.edu.cn/compsci/cn/cn06/1403260.htm`（中山大学）
  - `https://www.ece.pku.edu.cn/info/1008/2548.htm`、
    `https://www.ece.pku.edu.cn/info/1008/2550.htm`（北京大学）
  - `https://www.eet-china.com/mp/a340539.html`（EE Times China）
- **Rita Zhang = 张瑞华（四作），法定本名 Ruihua Zhang**：Rita 为英文名，
  法定专利与公开中文资料证实本名为 **Ruihua Zhang（张瑞华）**，公开职务为
  NVIDIA 解决方案与架构技术总监（高教科研与能源方向）。佐证 URL（已存档）：
  - 专利页：`https://patents.google.com/patent/US20260399350A1/en`、
    `https://patents.justia.com/patent/20260399350`
  - `https://baike.baidu.com/item/%E5%BC%A0%E7%91%9E%E5%8D%8E/50884961`
  - `https://m.cls.cn/detail/1463504`（财联社）
  - `https://www.eet-china.com/mp/a355576.html`（EE Times China）
  - `https://www.nvidia.cn/events/dpu-hackathon/`（NVIDIA 中国官网）
- **关键法定交叉证据（专利）**：专利 **`US 2026/0399350 A1`**（机器号
  `US20260399350A1`），标题 *Renewable Energy Forecasting with AI Models*，
  申请人 **NVIDIA Corporation**，发明人法定顺序为 **`Yujia Zhang, Yuzhou
  Zhang, Zhixiang Dai, Ruihua Zhang`**，主张临时申请优先权 **`63/816,828`**
  （申请日 2025-06-03）——优先权号与论文 Competing interests 声明
  （M0905–M0906）完全一致，且第 4 发明人写 `Ruihua Zhang`，直接锁定第四
  作者 Rita Zhang 的本名。

### 9.2 审稿平台、周期与实名审稿人

- **审稿公开形式**：不在 OpenReview 平台，而是 Nature Communications 官网
  **Transparent Peer Review file**（`MOESM2_ESM`，87 页 PDF，公开免费下
  载）。已归档 `projects/pv_pvod_day_ahead/literature/supplementary/zhang2026_peer_review_file.pdf`（SHA-256
  `7f7650f4...715f4650`），根目录用户下载的原件保留未删。
- **周期**：Received **2025-06-09**（M0020）→ Accepted **2026-05-18**
  （M0021），收稿到接收 **343 天** → Published online **2026-06-12**（官
  网 Published 字段，接收后 25 天）。官方 README 另写 `2025-06-04` 提交
  （来源日期差 5 天，备查）。
- **公开实名审稿人**：正文 M0910 致谢 **Simon Camal、Jihoon Moon** 及另
  **一位匿名审稿人**。档案内编号为 Reviewer #1、#2、#4（#3 为共同审稿培
  训跟随声明 R0095–R0096），官方未公布编号与实名的一一对应关系，勿强行
  对应。
- **全译正稿与笔记目录（2026-12-24 纯净直译定稿，严格区分）**：
  - **翻译正稿在 `projects/pv_pvod_day_ahead/cross_unet_review_pack/` 根目录，正好 3 份 Word，与 3 份原稿 PDF 文件数一一对应**：
    `01_CrossUnet_主论文_全译.docx`（918 段）、
    `02_CrossUnet_审稿档案_全译.docx`（1,680 段）、
    `03_CrossUnet_补充材料_全译.docx`（604 段）。
    **严格逐段 1:1（不合并、不跳段），每段开头标原 PDF 页码与 M/R/S 编号；
    正文纯翻译、零批注；所有小数与原稿 100% 一致（早期混入的批注、表格
    数字概括改写、参考文献漏标题已全部按英文重翻修复）。**
  - 子文件夹 `辅助_英中逐句对照/`：3 份上英下中对照 Word（同为 1:1 零批注）。
  - 子文件夹 `底稿_md（Word出错时反查）/`：3 份 `.md` 底稿（每条含英文原句
    + 中文译文 + 页码编号，与 Word 同源生成）及说明 txt。
  - 子文件夹 `笔记（非原稿翻译）/`：当前仅存核查主文档 `NC文章问题核查.md`
    （旧 `00`/`04`/`05` 临时笔记已于 2026-12-24 废弃清理，不再维护或引用）。
  - 机器档案与库在 `work/` 下：`audit_master.json`、`fulltext_bilingual.json`、
    `fulltext_search.db`。改译文只改 `fulltext_bilingual.json` 的 `zh` 后运行
    `mk_docx.py --key all` 与 `bi_store.py`。

### 9.3 最硬证据与一键复核命令（本地重新运行几秒完成，不碰 GPU 训练）

1. **基线死通道实证**：官方脚本参数下 CycleNet、PaiFilter、PatchTST 的功率
   输出与天气输入 `w` 无关（表 5/6 中 CycleNet/PaiFilter 各 15 个数全同是
   其必然结果）。前向测试用独立随机天气序列：三者功率差 `0` 至 `≤2.4e-7`
   （float32 精度），对照 iTransformer 差 `1.685`。
   - **测试陷阱提醒**：扰动天气若只写 `50*w1+100`，会被模型内实例归一化抵
     消（iTransformer 也只差 4.5e-6），必须用独立采样的天气序列。
   - 重新运行：`python -X utf8 projects/pv_pvod_day_ahead/cross_unet_review_pack/scripts/cu_deadchan.py`（结果
     写 `projects/pv_pvod_day_ahead/cross_unet_review_pack/work/dead_channel_proof.json`）。
2. **补充表不可复现矛盾**：既然三模型功率与天气无关，表 8（NWP）与表 9
   （卫星）成绩本应逐格全等；实测 PatchTST 在表 8/9 间 **20/20 格全不同**，
   CycleNet 16/20 不同，但部分格子又跨表全同（如 PaiFilter S-2 4d 三表全同
   `0.794/0.277/0.311`），证明混用了未披露的运行/版本或存在人工拼贴。
3. **S-2 站点错配与 S-3 抄 S-2 铁证**：S-2.csv 是 `station01`
   （`117.457, 38.183`）却按 station04（`114.87, 39.52`）报告；表 8 中
   S-3 Times-Net 4h/12h 与 S-2 全同，且隐含方差 `MSE/(1−R²)=1.34` 恰为
   S-2 方差（S-3 正常 1.74，偏离 23%）。
4. **DM 检验**：只测 AI 表 10 回避审稿质疑的 NWP 表；400 格中仅 3 格符号
   与表 10 均值差相反且**全在 S-2 4d 列**（MAE 对 Transformer `−9.04`、
   MSE 对 Transformer `+3.82`、对 TimeFilter `+24.00`）；(T,tp) 二维直接
   flatten 导致跨块目标时刻倒退配对，|DM| 高达 129.86。
5. **跨起报未来产品泄漏（NWP 主表）**：NWP 走 `Dataset_Custom` 连续切按
   valid-time 拼接的 `w_data`，距预测起点 >54h 的目标步所用起报初始化时
   间严格晚于预测起点（4d 约 43% 步、7d 约 67% 步）；AI 表走
   `Dataset_Deployment` 按 `(issue_time, valid_time)` 对齐无此泄漏，与
   Note 9 只测 AI 表并称“AI 才有真实提前期”互相印证。
6. 重新运行表格、隐含方差、重复三元组、DM 符号与 CSV 站点核验：
   `python -X utf8 projects/pv_pvod_day_ahead/cross_unet_review_pack/scripts/tab_scan.py`（报告在
   `projects/pv_pvod_day_ahead/cross_unet_review_pack/work/tab_scan_report.txt` 及对应 proof JSON）。
7. 免开 PDF 检索原文+译文（纯标准库，任意 Python 环境可运行）：
   `python -X utf8 projects/pv_pvod_day_ahead/cross_unet_review_pack/scripts/bi_query.py --keyword 关键词`
   或 `--id R0074 --context 2`；检索疑点库加 `--issues`。

### 9.4 我方实验状态与暂停事项（防误记为已完成）

- **已完成**：Cross-Unet 业务窗口 87 折 GPU 适配版 nRMSE_cap **14.13%**
  （95% CI 13.61–14.63，n=105,083），比 `lgbm_full`（12.93%）差 +1.19 pp
  （配对 CI 0.85–1.53），与 `linear_sw_cosz` 差 −0.03 pp（不显著）。属我
  方窗口/训练适配版（cutoff 前 24h 历史对目标日、起点差 40h、按月滚动、
  固定 lr=1e-4），非官方原生 80/10/10 单次训练原版。
- **去历史疑问当前证据边界**：我方业务窗口 3 折消融中“去全部历史实测”
  （13.10%）与 full（13.19%）基本持平（3 折不作统计显著结论）；`no_power`
  掉分大部分是 P-Corr 锚点硬编码功率列导致 corrcoef 变 NaN 被清零的**结构
  伪影**。原论文从未做“保留 NWP 只去历史功率”的干净消融。
- **暂停未做（GPU 空闲中，未授权不重启）**：官方原生条件复现 `cu_repro.py`
  因 pandas 3 拒绝 `freq='15T'` 启动即失败；用户关心的**“在作者原生条件
  下去除历史 vs 保留历史对比”尚未执行**。
