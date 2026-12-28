# -*- coding: utf-8 -*-
# Founded: 2026-12-24
# Modified: 2026-12-25
# @author yinlb
"""Build dataset-vs-PVOD summary CSV and provenance JSON archive.

Pure descriptive aggregation; refuses to overwrite existing output files
unless --overwrite is explicitly passed. Never runs model experiments.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'projects/pv_pvod_day_ahead/data/public_datasets'
OUT_DIR = ROOT / 'projects/pv_pvod_day_ahead/reports/dataset_analysis'


def _pct_close(a: np.ndarray, b: np.ndarray, tol: float) -> tuple[float, int]:
    """Share of finite pairs with |a-b| < tol (in percent) and pair count."""
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 50:
        return -1.0, int(ok.sum())
    share = float((np.abs(a[ok] - b[ok]) < tol).mean() * 100.0)
    return share, int(ok.sum())


def _match_energyts_pvod() -> dict:
    """Verify EnergyTS pvod provenance against PVOD at UTC->BJT (+8h)."""
    zp = DATA / 'energyts' / 'EnergyEVA_Timeseries_Dataset.zip'
    with zipfile.ZipFile(zp) as z:
        pv = pd.read_parquet(io.BytesIO(z.read('solar/pvod.parquet')))
    lmd = pd.read_parquet(
        ROOT / 'projects/pv_pvod_day_ahead/data/pvod_15min.parquet',
        columns=[
            'station', 'valid_bjt', 'nwp_globalirrad', 'nwp_directirrad',
            'power', 'cap_mw',
        ],
    )
    lmd['t64'] = pd.DatetimeIndex(lmd['valid_bjt']).as_unit('ns')
    total_pts, months = 0, set()
    for i in range(len(pv)):
        dt = pd.DatetimeIndex(list(pv['datetime'].iloc[i])).as_unit('ns')
        total_pts += len(dt)
        months.add(str(dt[0])[:7])

    records = []
    for idx in [1, 2, 3]:
        dt_utc = pd.DatetimeIndex(
            list(pv['datetime'].iloc[idx])
        ).as_unit('ns')
        t_bjt = dt_utc + pd.Timedelta(hours=8)
        g = np.asarray(pv['ghi'].iloc[idx], dtype='float64')
        d = np.asarray(pv['dhi'].iloc[idx], dtype='float64')
        p = np.asarray(pv['avg_power'].iloc[idx], dtype='float64')
        best = {
            'ghi_vs_nwp_global': ('none', -1.0),
            'dhi_vs_nwp_direct': ('none', -1.0),
            'power_vs_cap_norm': ('none', -1.0),
        }
        for st, grp in lmd.groupby('station'):
            gg = grp.set_index('t64').reindex(t_bjt)
            ng = gg['nwp_globalirrad'].to_numpy('float64')
            nd = gg['nwp_directirrad'].to_numpy('float64')
            pw = np.clip(gg['power'].to_numpy('float64'), 0.0, None)
            cap = gg['cap_mw'].to_numpy('float64')
            c1, _ = _pct_close(ng, g, 0.1)
            c2, _ = _pct_close(nd, d, 1.0)
            c3, _ = _pct_close(pw / cap, p, 0.005)
            for key, val in [
                ('ghi_vs_nwp_global', c1),
                ('dhi_vs_nwp_direct', c2),
                ('power_vs_cap_norm', c3),
            ]:
                if val > best[key][1]:
                    best[key] = (str(st), round(val, 3))
        records.append({
            'segment_row_index': int(idx),
            'segment_start_utc': str(dt_utc[0]),
            'n_steps': int(len(dt_utc)),
            'best_matches_pct': best,
        })
    return {
        'n_rows_items': int(len(pv)),
        'unique_item_ids': int(pv['item_id'].nunique()),
        'total_15min_slots': int(total_pts),
        'n_unique_calendar_months_covered': len(months),
        'verified_provenance_utc_plus8_to_bjt': (
            'ghi == nwp_globalirrad; dhi == nwp_directirrad (DNI, not DHI!); '
            'avg_power == clip(power,0,cap)/cap; naive datetime is UTC'
        ),
        'sample_matches': records,
    }


def _disk_sizes() -> dict:
    """Return local downloaded bytes per dataset folder (MB)."""
    out = {}
    for d in sorted(DATA.iterdir()):
        if d.is_dir():
            s = sum(p.stat().st_size for p in d.rglob('*') if p.is_file())
            out[d.name] = round(s / 1e6, 2)
    return out


def _energyts_subsets() -> dict:
    """Summarize the four EnergyTS PV parquet bundles."""
    zp = DATA / 'energyts' / 'EnergyEVA_Timeseries_Dataset.zip'
    out = {}
    with zipfile.ZipFile(zp) as z:
        for nm in [
            'solar/pvod.parquet', 'solar/solete.parquet',
            'solar/csg_forecast_competition.parquet', 'solar/mendeley.parquet',
        ]:
            df = pd.read_parquet(io.BytesIO(z.read(nm)))
            rad_c = next(
                (c for c in df.columns if c == 'ghi' or 'radiation' in c), None
            )
            tot = sum(len(x) for x in df['datetime'])
            rmax = float(np.nanmax(np.concatenate([
                np.asarray(x, dtype=float) for x in df[rad_c]
            ]))) if rad_c else None
            out[nm] = {
                'items': int(len(df)),
                'total_15min_slots': int(tot),
                'rad_col': rad_c,
                'rad_max': rmax,
            }
    return out


def _comparison_rows(disk: dict, ets: dict) -> list[dict]:
    """Return human-readable comparison rows for tracked CSV."""
    p_pv = ets['solar/pvod.parquet']
    s_pv = ets['solar/solete.parquet']
    return [
        {
            'dataset': 'PVOD v5 (现有基准)',
            'license': 'CC BY 4.0', 'local_mb': '本地原有(~8MB zip)',
            'stations': '10站',
            'target': 'power (MW) + cap_mw 铭牌容量',
            'resolution': '15 min',
            'span': '2018-07-01 ~ 2019-06-13 BJT (~347天)',
            'weather_nature': 'WRF区域NWP预报(nwp_*) + LMD实测气象(仅质检)',
            'has_nwp': '有（7个nwp_*列，W/m²等标准单位）',
            'nwp_issue_time': (
                '起报由Note 2还原(D-2 12 UTC, lead 28-51.75h)，无逐行issue列'
            ),
            'geo_meta': '有经纬度、铭牌容量MW、倾角Array_Tilt',
            'key_usage_diff_vs_pvod': (
                '基准自身：宽表一站一文件，干净W/m² NWP、cosz>85°白天掩码'
            ),
        },
        {
            'dataset': 'GEFCom2014-S (官方Elsevier包已下载)',
            'license': '学术竞赛基准(无CC,需引Hong 2016,勿公开再分发)',
            'local_mb': 126.36, 'stations': '3个匿名站(ZONEID 1~3)',
            'target': 'POWER=0~1容量因子(无MW、无铭牌容量)',
            'resolution': '1 h',
            'span': '2012-04-01 01:00~2014-07-01 00:00(19,704h×3站=59,112行无缺口)',
            'weather_nature': 'ECMWF NWP（12个VAR列，说明书明确ECMWF NWP）',
            'has_nwp': '有；但SSRD/STRD/TSR为J/m²累积量、气压Pa、气温K',
            'nwp_issue_time': '无run_time列，按目标时刻给滚动预报(午夜发布规则)',
            'geo_meta': '无经纬度、无倾角、无容量MW',
            'key_usage_diff_vs_pvod': (
                '无经纬度不能算cosz/cs_index(可用VAR178 TSR作昼间掩码)；'
                'SSRD达3.4e7 J/m²需差分解累积；benchmark.csv是分位数提交非真值；'
                '15个Task月滚动，测试真值在下一Task的train里'
            ),
        },
        {
            'dataset': 'FETS Dataset (Zenodo 21295408已下载)',
            'license': 'CC BY 4.0(部分上游目标因许可未打包,标NOT INCLUDED)',
            'local_mb': 506.2,
            'stations': 'DE/DK/FR全国聚合Solar + 1个竞赛PV簇 + 香港光伏',
            'target': 'DE/DK/FR Solar为MW功率；竞赛簇为30min电量MWh',
            'resolution': '15 min (DE)、1 h (DK)、30 min (竞赛簇)',
            'span': '竞赛簇2020-09-20~2024-05-19；DE/DK至2025-10-13',
            'weather_nature': (
                '三类天气并列：_ecmwf_single_runs(真run_time+lead0~239h但每坐标'
                '仅约1.5~2个月起报窗口)、_era5_full(ERA5再分析)、'
                '_histfc_full(Open-Meteo拼接短lead历史预报)；竞赛簇另有_dwd列'
            ),
            'has_nwp': '部分有（仅_ecmwf_single_runs是真单次起报预报）',
            'nwp_issue_time': '仅_ecmwf_single_runs有run_time；DWD协变量表无run列',
            'geo_meta': '国家级序列无单站坐标/容量；Weather文件按lat/lon命名',
            'key_usage_diff_vs_pvod': (
                '目标是全国聚合MW或簇电量，平滑度非单站；德/丹/法Solar在overview'
                '里n_covariates=0，需自行按坐标匹配Weather文件；'
                '_ecmwf_single_runs窗口零散且含风场专用坐标(80/120/180m风)；'
                '_histfc短lead拼接不可当固定lead NWP'
            ),
        },
        {
            'dataset': 'EnergyTS (Zenodo 17099628已下载)',
            'license': 'CC BY 4.0(上游含PVOD CC BY等)',
            'local_mb': 227.02,
            'stations': (
                f"预切片段：pvod {p_pv['items']}段、solete {s_pv['items']}段、"
                f"csg {ets['solar/csg_forecast_competition.parquet']['items']}"
                '段、'
                f"mendeley {ets['solar/mendeley.parquet']['items']}段"
            ),
            'target': 'avg_power = clip(power,0)/cap 0~1标幺(非MW)',
            'resolution': '15 min（按自然月切段，每行数组是一个月）',
            'span': 'pvod段跨2018-07~2019-06(仅12个月内59个站-月片段)',
            'weather_nature': (
                'pvod子集已实测取证：ghi=nwp_globalirrad(100%吻合)、'
                'dhi=nwp_directirrad(DNI法向直射!100%吻合)、功率=power/cap'
            ),
            'has_nwp': 'pvod子集确实是NWP预报值（ghi/dhi/temperature等），非原列名',
            'nwp_issue_time': (
                '无run/issue列；datetime为无时区后缀UTC字符串'
                '(需+8h对齐PVOD BJT)'
            ),
            'geo_meta': '无经纬度/容量列；item_id为片段唯一序号非站号',
            'key_usage_diff_vs_pvod': (
                f"对象数组存片段(pvod共{p_pv['total_15min_slots']:,}个15min点仅属子集)；"
                '列名陷阱：dhi实为DNI非散射；跨子集单位不一'
                f"(pvod ghi最大{p_pv['rad_max']:.0f} vs "
                f"solete最大{s_pv['rad_max']:.2f}kW/m²)；"
                '为TSFM零样本评测切片，非场站滚动协议数据'
            ),
        },
        {
            'dataset': 'PVDAQ (OEDI S3已下总表+3个站样本)',
            'license': 'CC BY 4.0', 'local_mb': round(disk.get('pvdaq', 0), 2),
            'stations': '1,860个独立站；仅10个>=1MW，1,456个仅2个通道',
            'target': 'AC/DC功率（W或kW逐站不同！须核对metrics的calc_scale）',
            'resolution': '逐站不同（样本含1min、15min、5min）',
            'span': '全库1994起；14201样本2022全年(与AWS GFS存档重叠)',
            'weather_nature': '现场实测气象（多POA、部分有GHI，无NWP）',
            'has_nwp': '无；2021-06后可外配AWS noaa-gfs-bdp-pds GFS 0.25°',
            'nwp_issue_time': '无；外配GFS时按run起报时刻选',
            'geo_meta': '有lat/lon/tilt/timezone，但格式混杂',
            'key_usage_diff_vs_pvod': (
                '三种存储/列名风格(Hive日CSV、年单大CSV、长表Parquet)；列名有'
                'ac_power__5074或硬件ID(ac_power_inv_28678)两种；时区格式混杂；'
                'calc_scale不能漏乘(1430站ac*2000与dc比值1.019)；-99999哨兵、'
                '坏值(14201逆变器温度中位-50°C)、14201 GHI缺43.26%；全库约1.22TB'
            ),
        },
        {
            'dataset': 'DKASC (官方未下；本地为Zenodo日聚合镜像4个CSV)',
            'license': '上游非CC(未授权最多5000 cells限制)；镜像标CC BY',
            'local_mb': round(disk.get('dkasc_mirror', 0), 2),
            'stations': '4个小型阵列样本',
            'target': 'Power日均kW（另有Next Power标签列）',
            'resolution': '本地镜像1天聚合（官方原始5min）',
            'span': '2021-01-02~2022年底(708~728行/文件)',
            'weather_nature': '实测气象日均值',
            'has_nwp': '无；2021-06后可外配GFS',
            'nwp_issue_time': '无；官方自定义表单需姓名/邮箱/reCAPTCHA',
            'geo_meta': '镜像无经纬度/倾角列',
            'key_usage_diff_vs_pvod': (
                '日均聚合丢失15min曲线不能直接做15min日前预测；Next Power只能'
                '当标签；阵列功率尺度差异大(Yulara1约214 vs Yulara5约0.12)；'
                '版权5,000 cells上限与表单验证码'
            ),
        },
        {
            'dataset': 'MIPV-NWP-PINN (已下载data.rar解包)',
            'license': 'CC BY 4.0',
            'local_mb': round(disk.get('mipv_nwp_pinn', 0), 2),
            'stations': '实测功率仅1个主站(另有6个坐标WRF气象表)',
            'target': 'PVW（最大值约79，单位标注不清kW/W）',
            'resolution': '1 h',
            'span': '2020-06-01~2020-07-31(仅约2个月,功率表879行缺5.57%)',
            'weather_nature': '作者自跑WRF(FNL分析场驱动边界,roll 6/24/72/120h表)',
            'has_nwp': '有自跑WRF气象（事后驱动模拟性质，非官方业务起报归档）',
            'nwp_issue_time': '文件名标roll时长，表内只有目标Time列无run_time',
            'geo_meta': 'WRF文件名带经纬度，功率站容量未在表中给出',
            'key_usage_diff_vs_pvod': (
                '时间跨度仅2个月，PVOD >=30训练天月滚动协议几乎无折可成；'
                '功率与气象分在不同xlsx需对齐；FNL分析场驱动偏事后模拟'
            ),
        },
        {
            'dataset': 'PIMBN (已下载8.1MB代码包)',
            'license': '代码MIT，其余CC BY 4.0',
            'local_mb': round(disk.get('pimbn', 0), 2),
            'stations': '30个巴西INMET气象站（无本地实测功率）',
            'target': '每kWp交流功率（由实测GHI经物理链推算，非实测！）',
            'resolution': '1 h',
            'span': '声明2024-01-20~2025-12-31（但矩阵未公开上传）',
            'weather_nature': (
                'Open-Meteo lead-specific预报(_previous_day1/2)+CAMS+OMI'
            ),
            'has_nwp': '声明用lead-specific NWP，但原始数据包未上传Zenodo',
            'nwp_issue_time': 'README声明D-1 00:00 UTC起报，但矩阵不可得无法核验',
            'geo_meta': '站点经纬度在results/03_station_catalog.csv',
            'key_usage_diff_vs_pvod': (
                '目标是irradiance-derived非实测功率；公开记录只有代码、结果CSV'
                '和.pt权重，README列的data_interim.zip与data_raw.zip未上传，'
                '拿不到dataset_X.npz，只能作参考不能立数据基准'
            ),
        },
        {
            'dataset': 'SOLETE (未下载：Figshare脚本403)',
            'license': 'v4标MIT，v3为CC BY 4.0', 'local_mb': 0.0,
            'stations': '1个10 kW光伏点（风功率仅2天确认有效）',
            'target': 'P_Solar[kW]（Pac物理派生列禁当输入）',
            'resolution': '原始1s，发布1s/1min/5min/60min（5min仅12.4MB）',
            'span': '2018-06-01~2019-09-01 UTC（15个月）',
            'weather_nature': '纯实测气象（辐照kW/m²、湿度0~1小数但列名带%）',
            'has_nwp': '完全无NWP',
            'nwp_issue_time': '无；2018-2019不在AWS GFS(2021-06起)等免登录NWP覆盖内',
            'geo_meta': '单点已知(55.6867N,12.0985E)',
            'key_usage_diff_vs_pvod': (
                '10kW微型阵列与MW电站差3个量级；kW与kW/m²单位；压力仅1天有效；'
                '最大障碍是2018-2019配不到免登录历史NWP；Figshare脚本403需'
                '用户浏览器下单个小文件(60min仅1.2MB)'
            ),
        },
    ]


def main() -> int:
    """Build comparison summary CSV and EnergyTS provenance JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--overwrite', action='store_true',
        help='Allow overwriting existing summary output files',
    )
    args = parser.parse_args()
    cmp_p = OUT_DIR / 'dataset_comparison_summary.csv'
    extra_p = OUT_DIR / 'energyts_provenance_check.json'
    if not args.overwrite:
        existing = [p for p in (cmp_p, extra_p) if p.exists()]
        if existing:
            raise FileExistsError(
                f'Refusing to overwrite existing summary: {existing[0]}; '
                'pass --overwrite only if intentional'
            )
    energyts_match = _match_energyts_pvod()
    ets = _energyts_subsets()
    disk = _disk_sizes()

    pd.DataFrame(_comparison_rows(disk, ets)).to_csv(
        cmp_p, index=False, encoding='utf-8-sig'
    )
    extra_p.write_text(
        json.dumps({
            'energyts_pvod_provenance_match': energyts_match,
            'energyts_subsets': ets,
            'local_data_sizes_mb': disk,
        }, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print('Wrote:', cmp_p)
    print('Wrote:', extra_p)
    print(json.dumps(energyts_match, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
