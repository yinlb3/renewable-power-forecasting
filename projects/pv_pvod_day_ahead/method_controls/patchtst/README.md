# PatchTST smoke（2026-12-22）

状态：**只做了 1 个 epoch 的 smoke；没有可信的完整复现结果。**
未写入 `projects/pv_pvod_day_ahead/reports/method_benchmark.csv`，不能把它当统一协议结果。

## 来源

- 方法：Nie et al. 2023, *A Time Series is Worth 64 Words*（ICLR 2023）。
- 代码：`projects/pv_pvod_day_ahead/local_src/zju_pv_power/`，clone 自
  `ZjuMachine/PV-power` 的 commit `bfd6bd5080ee33f2fff0395fd0c394c9ab8fcb2a`，
  Apache-2.0。原入口 `use_patchtst.py`。
- 数据：`projects/pv_pvod_day_ahead/local_src/zju_pv_power/full_dataset.zip` 解压后的
  `projects/pv_pvod_day_ahead/local_src/zju_pv_power/dataset/All_dataset/`。S-1=station00，S-2=station01，
  S-3=station07，S-4=station08（从 CSV Location 列核对）。
  **但 2026 NC Table 1 的 S-2 坐标对应 station04，不是 station01**；
  正文说选 0,4,7,8。仓库 S-2 与论文不一致；本 smoke 只用 S-1，
  S-1 两边都对得上 station00，不受影响。
- 本次 code diff 汇总在 `projects/pv_pvod_day_ahead/local_src/zju_pv_power/PATCHTST_LOCAL_CHANGES.md`。
- Git 入库边界：上游代码快照与本地适配文件均只留本地 `local_src/zju_pv_power/`
  （Git 忽略，不入库）；上游数据压缩包
  `full_dataset.zip`、解压后的数据集和 `results/`、`test_results/`、
  `img/` 只留本地（已被 `.gitignore` 排除），需重跑时从上游仓库获取
  对应 commit 的压缩包解压到本地。日志 `logs/smoke_S1_e1.log` 同样只留
  本地（`.log` 被忽略），入库的指标摘要是本目录 `smoke_summary.json`。

## 实际跑的命令（单站 S-1，1 epoch）

在已激活且满足根目录 `requirements.txt` 的环境中，进入本地代码目录
后运行（跨平台命令，环境变量请按当前 shell 语法设置：PowerShell 用
`$env:PVOD_TRAIN_EPOCHS='1'` 等，bash 用 `export PVOD_TRAIN_EPOCHS=1`）：

```bash
# 先 cd 到 projects/pv_pvod_day_ahead/local_src/zju_pv_power（仅本次运行的工作目录）
# 设置环境变量：PVOD_TRAIN_EPOCHS=1, PVOD_PATIENCE=1, PVOD_PRED_LENS=96, OMP_NUM_THREADS=8
python -X utf8 run_patchtst_bda.py --station_name S-1 --root_path ./dataset/All_dataset/ --num_workers 0 --freq 15min
```

本地运行日志在上游代码运行目录的 `logs/smoke_S1_e1.log`（不入 Git，重跑环境
若无此文件需重跑生成）；入库指标摘要为本文件同目录的 `smoke_summary.json`
（仓库根相对路径
`projects/pv_pvod_day_ahead/method_controls/patchtst/smoke_summary.json`）。

## 运行结果

- 输入的官方设置：seq_len=96，label_len=96，pred_len=96，
  patch_len=32，stride=4，d_model=64，n_heads=4，e_layers=3，
  d_ff=2048，dropout=0.05，batch=128，lr=1e-4，decomposition=1，
  revin=1；enc_in=13 = 7 个历史量（LMD6+power）+ 6 个未来 NWP；
  S-1 的 train/val/test = 23002/2805/2804 个滑窗。
- 1 个 epoch 的 epoch time **1205.1 s（20.1 min，CPU）**，179 步。
  Val loss 0.96305（首个 epoch，inf→0.963）。
- 1 epoch 后 test：反归一化后 MSE **1.0419 MW²**，MAE **0.7987 MW**，
  R² **0.561**（代码打印）。`drop_last=True`，实际评 2688 个窗口；
  这只是训练不足的 smoke 数字，不能与已训练论文/基线比较。
- 产物（官方脚本输出）：`local_src/zju_pv_power/results/PatchTST/96/.../metrics.npy`
  等 7 个文件，以及 `test_results/.../*.png` 21 张；要复用时从该目录取。

## 环境兼容与最小改动（不改变模型）

1. 新增 `seaborn.py` 空 stub，因为 `models/Cross_Unet.py` 有一句未使用的
   `import seaborn`，本机没有 seaborn；不能改环境安装。
2. `run_patchtst_bda.py` 是 `use_patchtst.py` 的副本，只改：
   - 固定 CPU（脚本原设 CUDA）；`CUDA_VISIBLE_DEVICES=''`；
     项目规范为 8 CPU 线程，环境设 OMP_NUM_THREADS=8；
   - 把硬编码的 5 个 pred_len 循环改为读 `PVOD_PRED_LENS`（这里=96）；
   - 把硬编码 epoch=100/patience=10 改为读环境，
     本次 smoke 用 1/1；
   - pandas 3 不接受 `15T`，命令行改为 `--freq 15min`（原 CLI 支持）；
   - `--num_workers 0` 避免 Windows worker 问题。
3. 前两次失败：seaborn 缺包；`15T` 在 pandas 3 的 ValueError。
   都已记录在 `logs/smoke_S1_e1.log` 的前部（最终文件已由重跑覆盖）。

## 停止原因和下一步

**CPU-only 项目规范下，1 个 epoch 已 20.1 分钟；100 epoch×1 站×1 个
horizon 约 33 小时，原脚本 5 个 horizon×4 站不可行。** 不冒充完整复现。
按方案“算力不够就记录 blocking 并换下一候选”：下一候选改做便宜且
同样高引的 **DLinear**（先读官方 LTSF-Linear 实现）。
