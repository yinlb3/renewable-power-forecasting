# PVOD 2021 作者案例复现与审计

更新：2026-12-28。概述见 `projects/pv_pvod_day_ahead/report_cn.md` 第 4 节；本文件记录输入、
运行方式与关键审计结论。

## 来源与输入

- 作者仓库 `https://github.com/yaotc/PVODataset`（本地副本 commit
  `c74e41cf0d9a79b14e3c5a7842cf6b3a22a8a857`，上游 MIT）。官方脚本
  `src/Demo_Kpv.py`、`src/demo_K_pv.ipynb`、`src/SampleCode.ipynb`。
- 论文：Yao et al., *Solar Energy* 230 (2021) 122–130，DOI
  `10.1016/j.solener.2021.09.050`。原文称该案例为 “a toy example”，
  不是训练/测试预测基准。
- 案例：station07，北京时间 2019-03-17 至 2019-03-19；另补 2019-03-06
  晴日检查。S8 没有可核对的公开数值结果。
- 三份 McClear 输入：`projects/pv_pvod_day_ahead/local_src/PVODataset_repo/datasets/McClear/` 下的
  `s7_clr_data_17-19.csv`、`s7_clr_data.csv`、`s7_clr_data_6-7.csv`。
  来源为 SoDa 网站 CAMS McClear 服务（Yao et al. 2021 第 126 页脚注 4：
  `http://www.soda-pro.com/web-services/radiation/cams-mcclear`）；是作者
  下载的固定晴空产品，不在 PVOD v5 zip 内。McClear 量与单位是每
  15 min 累计 `Wh/m²`，乘 4 才是平均 `W/m²`。
- **`projects/pv_pvod_day_ahead/local_src/PVODataset_repo/`、McClear CSV、`projects/pv_pvod_day_ahead/local_src/vendor/` 都只留
  本地、Git 忽略、不随仓库分发。** 新环境需自行取得作者仓库并把三个
  CSV 放到上述本地路径；原 PVOD 数据通过 `prepare_data.py` 恢复。

## 运行

前提：`projects/pv_pvod_day_ahead/prepare_data.py` 已生成原始 CSV 与处理表；
三份 McClear 文件已在本地；本地 `local_src/vendor/`（完整路径
`projects/pv_pvod_day_ahead/local_src/vendor/`）已备好（pvlib 0.8.1、
pysolar 0.9、pytz 2026.6，兼容补丁见下）。新机器离线重建 vendor 时，
先把原 wheel 放进上述 `local_src/vendor/wheels/` 目录，再运行：

```bash
python -X utf8 projects/pv_pvod_day_ahead/author_case/vendor_wheels.py patch --wheels-dir projects/pv_pvod_day_ahead/local_src/vendor/wheels --out projects/pv_pvod_day_ahead/local_src/vendor
```

该脚本只写入缺失文件、绝不覆盖已有文件、不安装任何包；联网下载 wheel 用
其子命令 `download`（只执行 `pip download --no-deps`）。切勿把
`pvlib/_version.py` 或 `pvlib/_deprecation.py` 当作 `_*.py` 临时文件删除。
然后：

```bash
python -X utf8 projects/pv_pvod_day_ahead/author_case/run_cases.py
```

`run_cases.py` 先检查输入（缺失时打印恢复指引并返回 2），再为子进程
设置 `PYTHONPATH`（不改 `sys.path`）依次运行：原样作者 demo、记录数/
QC 阈值/逐项 variant 审计、改正版 3 月 17–19 日、改正版 3 月 6 日。
单独运行脚本时，需把 `projects/pv_pvod_day_ahead/local_src/vendor` 和（前两个脚本）
`projects/pv_pvod_day_ahead/local_src/PVODataset_repo/src` 加入 `PYTHONPATH`。

## 兼容补丁（不改算法、不安装包）

原环境钉住 numpy 1.18.4 / pandas 1.1.3 / pvlib 0.8.1；本项目环境为
numpy 2 / pandas 3。本地源码副本做了以下兼容修改：
`np.Inf → np.inf`（pvsystem.py、singlediode.py）、`np.NaN → np.nan`
（pvlib 的 surfrad.py、srml.py 及作者 `src/utils.py`）、
`solarposition.py` 三处 `time.astype(np.int64)` 改为
`time.as_unit('ns').astype(np.int64)`（否则太阳高度约 −59°、AC 峰值仅
约 0.1 MW 而非约 16 MW）、pytz 用 2026.6 以兼容 pandas 3。

## 关键结果与发现

- 原样复现（兼容补丁后）与 notebook 一致：原始 271,968 条、`qc=True`
  36,072 条、PV_CLR 峰 16.118 MW、Kpv 最大 1.028、2019-03-17/18 的 K
  中位 0.940/0.343（`PV_CLR > 1 MW` 白天）；PV_CLR–实测 RMSE 0.956/
  4.948 MW。03-06 原设置 K 中位 0.835。
- 发现的官方 demo 问题（逐项证据见本地 `demo_variant_audit.csv`）：
  1. 时间索引年份写死 2018；McClear 切片与北京日错位一天。
  2. `orientation_strategy` 把传入倾角 33° 悄悄覆盖为纬度 36.644°，
     而非 metadata 的 31°。
  3. 读入的 LMD 温度未传给 ModelChain，代码使用默认 20°C、0 风速。
  4. 把 15 min 累计 `Wh/m²` 当成 `W/m²`，并额外乘一个无来源的 135
     缩放；按 metadata 应为 40 台等效单元、乘 4 换算。改正后 PV_CLR
     峰 15.974 MW、03-17 K 中位 0.771、03-18 0.304，“晴天 K≈1”不成立。
  5. QC 上界误用 `lmd_diffuseirrad` 而非常数 `E_0n`，且天顶角固定 33°；
     官方 QC 只留 271,968 行中的 36,072 行，不是有物理意义的筛选。
  6. 小问题：`range_calc_KPV` 传入 193 个功率值而 `mc.ac` 只有 192 个。
- 改正后定性排序仍在（03-06 更平、03-17 K 高于 03-18），但数值取决于
  上述修正；复现官方图要用原代码，作为定量基线必须用改正定义并重新
  确认 Kpv 归一化。

## 输出

本地 `projects/pv_pvod_day_ahead/author_case/reports/`：`demo_baseline_summary.json`、
`demo_baseline_daily.csv`、`demo_variant_audit.csv`、
`official_record_counts.csv`、`qc_threshold_check.csv`、
`demo_corrected_summary.json`、`demo_march6_*` 等（小型汇总表按
`.gitignore` 白名单可入库；图片与时间序列只留本地）。
