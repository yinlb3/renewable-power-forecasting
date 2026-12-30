# -*- coding: utf-8 -*-
# Founded: 2026-12-29
# Modified: 2026-12-29
# @author yinlb
"""Local pre-experiment verification suite (unit, integration and demo).

Runs without transformers (toy/cache paths and synthetic data) and
optionally runs a tiny random-init Qwen3.5 interface test when
transformers is installed in the user-managed environment.

Usage:
  python -X utf8 run_demo.py
  python -X utf8 run_demo.py --real-hf
"""

import argparse
import ast
import importlib.util
import json
import subprocess
import sys
from src.utils import fresh_tmp_dir
import time
from pathlib import Path

import numpy as np
import torch

from src.backbones import CachedTextBackbone, build_lookup_indices
from src.bundle import build_data_bundle
from src.config import apply_overrides, load_config
from src.demo_data import make_demo_bundle, write_mock_cache_npz
from src.lora import LoRALinear, inject_lora
from src.models import NwpLlmForecaster
from src.prompting import PromptBuilder
from src.runner import ExperimentRunner
from src.site import compute_poa, load_site_table, solar_angles
from src.utils import project_dir, repo_root, resolve_path

_P = project_dir()


def _lint_project() -> list[str]:
    """Run strict style checks on all project py files and config.yaml."""
    issues = []
    files = sorted(_P.glob('*.py')) + sorted((_P / 'src').glob('*.py'))
    for p in files:
        raw = p.read_bytes()
        rel = p.name
        if raw.startswith(b'\xef\xbb\xbf'):
            issues.append(f'BOM: {rel}')
        text = raw.decode('utf-8')
        if any(ord(ch) >= 128 for ch in text):
            issues.append(f'non-ASCII char in py file: {rel}')
        lines = text.splitlines()
        if len(lines) > 1000:
            issues.append(f'file >1000 lines ({len(lines)}): {rel}')
        for i, ln in enumerate(lines, 1):
            if len(ln) > 80:
                issues.append(f'line>80 ({len(ln)}) {rel}:{i}')
            if 'sys.' + 'path' in ln:
                issues.append(f'forbidden path mutation ref {rel}:{i}')
        tree = ast.parse(text, filename=str(p))
        is_entry = p.parent == _P
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in getattr(node, 'names', [])]
                mod = getattr(node, 'module', '') or ''
                if 'transformers' in mod or 'transformers' in names:
                    issues.append(f'top-level transformers import {rel}')
            if is_entry and isinstance(node, ast.FunctionDef):
                if node.name != 'main' and not node.name.startswith('_'):
                    issues.append(f'entry helper without _ prefix {rel
                        }:{node.name}')
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ln = (node.end_lineno or node.lineno) - node.lineno + 1
                lim = 500 if node.name == 'main' else 200
                if ln > lim:
                    issues.append(f'func>limit ({ln}) {rel}:{node.name}')
            if isinstance(node, ast.Name) and node.id == 'Any':
                issues.append(f'Any used {rel}:{node.lineno}')
            if isinstance(node, ast.ClassDef):
                bs = [b.id for b in node.bases if isinstance(b, ast.Name)]
                is_exc = any('Error' in b or 'Exception' in b for b in bs)
                m_names = [
                    m.name for m in node.body if isinstance(m, ast.FunctionDef)
                ]
                if not is_exc and 'copy' not in m_names:
                    issues.append(f'class missing copy() {rel}:{node.name}')
    for i, ln in enumerate((_P / 'config.yaml').read_text(
            encoding='utf-8').splitlines(), 1):
        if len(ln) > 80:
            issues.append(f'yaml line>80 ({len(ln)}) config.yaml:{i}')
    return issues


def _test_config(cfg: dict) -> None:
    for bad in [
        {'split': {'pos1': 0.85, 'pos2': 0.8}},
        {'strategy': {'autoregressive_power_feedback': True}},
        {'strategy': {'infer_horizon_hours': 99}},
        {'model': {'num_encoder_type': 'bad'}},
        {'strategy': {'full_horizon_nwp_source': 'external_runs'}},
        {'unknown_top_key': 1},
    ]:
        try:
            apply_overrides(cfg, bad)
        except (ValueError, KeyError):
            continue
        raise AssertionError(f'Expected config rejection failed for {bad}')
    for m in ('patch_attn', 'cross_var_attn', 'gdn_ssm'):
        apply_overrides(cfg, {'model': {'num_encoder_type': m}})


def _test_core_compat() -> None:
    import pandas as pd
    from src.utils import load_core_file
    cm = load_core_file('metrics.py', 'cm_test')
    cb = load_core_file('bootstrap.py', 'cb_test')
    rng = np.random.default_rng(7)
    n = 200
    y = rng.uniform(0, 100, n)
    cap = np.full(n, 100.0)
    pa = np.clip(y + rng.normal(0, 8, n), 0, None)
    pb = np.clip(y + rng.normal(0, 12, n), 0, None)
    df = pd.DataFrame(
        {
            'y': y, 'cap_mw': cap, 'day': [
                '2019-01-01'] * 50 + [
                '2019-01-02'] * 50 + [
                '2019-01-03'] * 50 + ['2019-01-04'] * 50, 'a': pa, 'b': pb})
    d = cm.basic_metrics(df, 'a')
    assert list(d.keys()) == [
        'n', 'rmse_mw', 'nrmse_cap_pct', 'mae_mw', 'bias_mw', 'r2'], d.keys()
    ext = cm.basic_metrics(df, 'a', include_extended=True)
    assert 'nmae_cap_pct' in ext
    for k in d:
        assert abs(d[k] - ext[k]) < 1e-12
    exp_nrmse = 100.0 * float(np.sqrt(np.mean(((y - pa) / cap) ** 2)))
    assert abs(d['nrmse_cap_pct'] - exp_nrmse) < 1e-10
    assert abs(cm.relative_reduction_pct(10.0, 8.0
        ) + cm.relative_change_pct(10.0, 8.0)) < 1e-12
    assert abs(cm.relative_reduction_pct(10.0, 8.0) - 20.0) < 1e-12
    pv = cm.paired_dm_pvalue(y, pa, pb, hac_lag=3)
    assert 0.0 <= pv <= 1.0
    ci0, co0 = cb.paired_bootstrap(df, 100, 42, ['a', 'b'], bases=['b'])
    ci1, co1 = cb.paired_bootstrap(df, 100, 42, [
            'a', 'b'], bases=['b'], include_rel=True)
    assert list(co0.columns) == [
        'contrast', 'diff_pp', 'ci_low_pp', 'ci_high_pp', 'prob_better']
    assert 'rel_change_pct' in co1.columns
    assert np.allclose(co0['diff_pp'].values, co1['diff_pp'].values)


def _test_site_and_prompt(cfg: dict) -> None:
    meta_path = resolve_path(
        'data/pvod/raw/PVOD_v1.0/metadata.csv')
    if meta_path.is_file():
        cap_map = {}
        import pandas as pd
        mdf = pd.read_csv(meta_path)
        for _, r in mdf.iterrows():
            cap_map[str(r['Station_ID'])] = float(r['Capacity']) / 1000.0
        st = load_site_table(meta_path, cap_map)
        assert abs(st.get('station04').tilt_deg - 37.0) < 1e-6
        assert st.get('station02').vector()[-1] > 0.5
        assert st.get('station09').dc_ac_ratio > 1.1
    ts = pd.Series(pd.date_range(
            '2019-06-21 00:00', periods=96, freq='15min', tz='UTC'))
    cz, saz, caz, _, _ = solar_angles(ts, np.full(96, 38.0), np.full(96, 115.0))
    poa, tc = compute_poa(np.maximum(cz, 0) * 900, np.maximum(cz, 0
        ) * 600, cz, np.arctan2(saz, caz), 33.0, 180.0, 0.2, np.full(96, 20.0))
    assert np.all(poa >= 0) and np.all(tc >= -20) and cz.max() > cz.min()
    pb = PromptBuilder(cfg)
    info = load_site_table(meta_path, cap_map).get(
        'station00') if meta_path.is_file() else None
    if info is None:
        from src.site import SiteInfo
        info = SiteInfo('s0', 38, 115, 20, 33, 180, 1.0, 100, 22, 0.0)
    t1 = pb.build_text(np.linspace(0, 800, 96), np.linspace(0, 0.8, 96), info)
    custom_p = 'CUSTOM_OVERCAST_MARKER'
    cfg2 = apply_overrides(cfg, {
        'prompt': {'regime_phrases': {'overcast_low_irradiance': custom_p}}
    })
    t2 = PromptBuilder(cfg2).build_text(
        np.ones(96) * 5, np.ones(96) * 0.05, info
    )
    new_static = cfg['prompt']['static_text'] + ' EXTRA'
    cfg3 = apply_overrides(cfg, {
        'prompt': {'kind': 'static', 'static_text': new_static}
    })
    t3 = PromptBuilder(cfg3).build_text(
        np.ones(96) * 100, np.ones(96) * 0.2, info
    )
    assert custom_p in t2 and t3.endswith(new_static)
    t4 = pb.build_text(np.ones(96) * 900, np.ones(96) * 0.8, info)
    assert t1 != t3 and len(t4) > 0


def _test_real_pvod_windows(cfg: dict) -> None:
    pq = resolve_path(cfg['paths']['pvod_parquet'])
    if not pq.is_file():
        print('[SKIP] PVOD parquet missing on this machine', flush=True)
        return
    rcfg = apply_overrides(cfg, {
        'data': {'max_stations': 2},
        'split': {'window_days': 7, 'window_stride_days': 2},
        'strategy': {'infer_horizon_hours': 168},
        'site': {'use_local_features': True},
    })
    b = build_data_bundle(rcfg)
    assert len(b.train) > 0 and len(b.val) > 0 and len(b.test) > 0
    tr_d = set()
    for s in b.train.meta_arrays()['station']:
        pass
    # Verify train/val/test day sets per station are strictly disjoint.
    for st in sorted(set(b.test.meta_arrays()['station'])):
        tr_days = set(np.unique(b.train.meta_arrays()['day'][
                    b.train.meta_arrays()['station'] == st]).tolist())
        va_days = set(np.unique(b.val.meta_arrays()['day'][
                    b.val.meta_arrays()['station'] == st]).tolist())
        te_days = set(np.unique(b.test.meta_arrays()['day'][
                    b.test.meta_arrays()['station'] == st]).tolist())
        assert not (tr_days & va_days) and not (
            tr_days & te_days) and not (va_days & te_days)
    from src.metrics_eval import (
        compute_overall, flatten_predictions, merge_model_predictions,
    )
    L = b.test.horizon_len
    fake_pred = np.tile(np.linspace(0.05, 0.4, L), (
            len(b.test), 1)).astype('float32')
    fr_a = flatten_predictions(b.test, fake_pred, 'patchtst', rcfg)
    fr_b = flatten_predictions(b.test, fake_pred * 0.9, 'ours', rcfg)
    mg = merge_model_predictions({'patchtst': fr_a, 'ours': fr_b
        }, ['patchtst', 'ours'])
    keys = mg[['station', 'day', 'slot']]
    assert len(keys.drop_duplicates()) == len(mg)
    rcfg_small = apply_overrides(rcfg, {'metrics': {'n_boot': 40}})
    tab = compute_overall(mg, ['patchtst', 'ours'], rcfg_small, primary='ours')
    assert np.isfinite(tab['overall']['nrmse_cap_pct'].values).all()
    print(f'Real PVOD slice OK: test={len(b.test)} rows={
            len(mg)} nrmse_ok', flush=True)


def _test_lora_and_gradients(cfg: dict) -> None:
    torch.manual_seed(3)
    base = torch.nn.Linear(16, 16)
    for p in base.parameters():
        p.requires_grad_(False)
    lora = LoRALinear(base, 4, 8.0)
    x = torch.randn(5, 16)
    with torch.no_grad():
        diff = (lora(x) - base(x)).abs().max().item()
    assert diff < 1e-6, f'LoRA initial identity violated: {diff}'
    with torch.no_grad():
        lora._b.weight.add_(torch.randn_like(lora._b.weight) * 0.5)
    f_mod = lora(x)
    f_func = torch.nn.functional.linear(x, lora.weight, lora.bias)
    assert torch.allclose(
        f_mod, f_func, atol=1e-5), 'Functional path missed LoRA!'
    out = lora(x).sum()
    out.backward()
    assert lora._b.weight.grad is not None and lora._b.weight.grad.abs(
    ).sum() > 0
    assert base.weight.grad is None

    found = inject_lora(torch.nn.Sequential(torch.nn.Linear(
                8, 8)), ['0'], 2, 4.0)
    assert len(found) == 1

    b = make_demo_bundle(apply_overrides(cfg, {
        'split': {'window_days': 1}, 'strategy': {'infer_horizon_hours': 24},
        'model': {
            'd_model': 16, 'n_heads': 2,
            'context_patch_len': 8, 'context_patch_stride': 8
        },
        'training': {'device': 'cpu'},
    }), n_days=30, n_stations=2)
    sample_batch = b.train[0]
    batch = {k: v.unsqueeze(0) for k, v in sample_batch.items(
        ) if isinstance(v, torch.Tensor)}
    batch['prompt_ids'] = torch.full_like(batch['prompt_ids'], 5)
    batch['prompt_mask'] = torch.ones_like(batch['prompt_mask'])

    for enc_t in ('patch_attn', 'cross_var_attn', 'gdn_ssm'):
        c = apply_overrides(cfg, {
            'split': {'window_days': 1
            }, 'strategy': {'infer_horizon_hours': 24},
            'model': {
                'num_encoder_type': enc_t, 'd_model': 16, 'n_heads': 2,
                'context_patch_len': 8, 'context_patch_stride': 8,
                'allow_toy_backbone': True, 'llm_mode': 'hf_frozen'
            },
            'training': {'device': 'cpu'},
        })
        m = NwpLlmForecaster(
            c, b.train.x_dim, b.train.site_dim, 96, b.train.prompt_hashes)
        y = m(batch)
        assert y.shape == (1, 96) and torch.isfinite(y).all()

    # Zero-init gate: perturb film weights at gate=0 -> unchanged output.
    c_zero = apply_overrides(c, {'model': {'gate_init': 0.0}})
    m = NwpLlmForecaster(
        c_zero, b.train.x_dim, b.train.site_dim, 96, b.train.prompt_hashes)
    m.eval()
    with torch.no_grad():
        y0 = m(batch).clone()
        m._film.weight.add_(torch.randn_like(m._film.weight) * 5.0)
        y1 = m(batch).clone()
    assert torch.allclose(
        y0, y1, atol=1e-6), 'Zero-init gate leaked LLM signal at step 0!'
    # Train gate + soft prompts two steps: soft prompt grad becomes non-zero.
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters(
            ) if p.requires_grad], lr=1e-2)
    for step in range(3):
        opt.zero_grad()
        loss = (m(batch) - batch['y']).pow(2).mean()
        loss.backward()
        if step == 2:
            g = m.llm_branch._soft_param.grad
            assert g is not None and g.abs(
            ).sum() > 0, 'Soft prompt has no gradient after gate opens.'
        opt.step()

    # Route C LoRA gradient on toy body: B gets grad at step 0, base frozen.
    cc = apply_overrides(c, {'model': {'llm_mode': 'hf_lora'}})
    mc = NwpLlmForecaster(
        cc, b.train.x_dim, b.train.site_dim, 96, b.train.prompt_hashes)
    mc(batch).sum().backward()
    lora_bs = [p for n, p in mc.named_parameters(
        ) if '_b.weight' in n and p.requires_grad]
    assert lora_bs and all(
        p.grad is not None for p in lora_bs), 'LoRA B params missing gradient.'


def _test_cache_and_extract_cli(cfg: dict) -> None:
    import json
    tmp = fresh_tmp_dir('llm_extract_test_')
    texts_file = tmp / 'prompts.txt'
    texts_file.write_text(
        'alpha prompt\nbeta prompt\ngamma prompt\ndelta prompt\n',
        encoding='utf-8',
    )
    out_npz = tmp / 'mock_out.npz'
    script = _P / 'extract_feat.py'
    r1 = subprocess.run([sys.executable, '-X', 'utf8', str(
                script), '--texts-file', str(texts_file
            ), '--mock', '--limit', '3', '--out', str(out_npz)
        ], capture_output=True, text=True, encoding='utf-8')
    assert r1.returncode == 0, f'extract CLI failed: {r1.stdout}\n{r1.stderr}'
    r2 = subprocess.run([
            sys.executable, '-X', 'utf8', str(script), '--texts-file', str(
                texts_file), '--mock', '--out', str(out_npz)
        ], capture_output=True, text=True, encoding='utf-8')
    assert r2.returncode != 0, 'extract CLI overwrote an existing output file!'

    # Resume merge into a brand-new out file.
    out_full = tmp / 'merged_full.npz'
    r3 = subprocess.run([sys.executable, '-X', 'utf8', str(
                script), '--texts-file', str(texts_file
            ), '--mock', '--resume-from', str(out_npz), '--out', str(
                out_full)], capture_output=True, text=True, encoding='utf-8')
    assert r3.returncode == 0, f'resume merge failed: {r3.stderr}'
    z = np.load(out_full, allow_pickle=False)
    assert len(z['hashes']) == 4

    # Test CachedTextBackbone global lookup with shuffled samples.
    c = apply_overrides(cfg, {'model': {'allow_toy_backbone': True}})
    cb = CachedTextBackbone(list(z['hashes']), str(out_full), 16, True)
    from src.backbones import build_lookup_indices
    shuffled = list(z['hashes'])[::-1]
    lookup = build_lookup_indices(list(z['hashes']), shuffled)
    cb.eval()
    with torch.no_grad():
        b0 = {k: torch.zeros(4, dtype=torch.long
            ) for k in ('prompt_ids', 'prompt_mask')}
        b0['prompt_lookup'] = torch.tensor(lookup)
        y_perm = cb(b0)
        b0['prompt_lookup'] = torch.tensor(lookup[::-1].copy())
        y_orig = cb(b0)
    assert torch.allclose(y_perm[0], y_orig[
            -1], atol=1e-6), 'Cache lookup order mismatch!'


def _test_runner_demo(cfg: dict) -> None:
    dc = apply_overrides(cfg, {
        'split': {'window_days': 2, 'window_stride_days': 1},
        'strategy': {'infer_horizon_hours': 48},
        'model': {
            'd_model': 16, 'n_heads': 2, 'n_layers': 1,
            'context_patch_len': 12,
            'context_patch_stride': 12, 'allow_toy_backbone': True,
            'cache_npz_path': '',
        },
        'training': {
            'device': 'cpu', 'epochs': 1,
            'patience': 1, 'batch_size': 4, 'eval_batch_size': 8
        },
        'metrics': {'n_boot': 30},
        'experiments': {
            'exp1': {'models': ['patchtst', 'cross_var', 'ours']},
            'artifacts': {'reuse': False},
        },
        'estimates': {'enabled': False},
    })
    b = make_demo_bundle(dc, n_days=28, n_stations=2)
    tmp = fresh_tmp_dir('llm_runner_test_')
    out_dir = tmp / 'run_a'
    runner = ExperimentRunner(dc, bundle=b, allow_demo_toy=True)
    summary = runner.run([1, 2, 3, 4], out_dir, seeds=[int(cfg['seed'])])
    assert sorted(summary.keys()) == ['exp1', 'exp2', 'exp3', 'exp4']
    expected = [
        'exp1_metrics_overall.csv', 'exp1_contrasts.csv',
        'exp4_by_lead_day.csv', 'run_summary.json'
    ]
    if bool(cfg['metrics']['dm_enabled']):
        expected.append('exp1_dm.csv')
    else:
        assert not (out_dir / 'exp1_dm.csv').exists()
    for fname in expected:
        assert (out_dir / fname).is_file(), f'Missing runner output {fname}'
    try:
        runner.run([1], out_dir, seeds=[int(cfg['seed'])])
    except FileExistsError:
        pass
    else:
        raise AssertionError('Runner did not refuse existing run_dir!')


def _test_real_hf_if_available(cfg: dict) -> None:
    if importlib.util.find_spec('transformers') is None:
        msg = '[SKIP] transformers missing; real qwen3_5 test skipped.'
        print(msg, flush=True)
        return
    from transformers import AutoConfig, AutoModel
    tcfg = AutoConfig.for_model(
        'qwen3_5',
        text_config={
            'hidden_size': 64, 'intermediate_size': 128, 'num_hidden_layers': 4,
            'num_attention_heads': 4, 'num_key_value_heads': 2,
            'vocab_size': 512, 'head_dim': 16
        },
        vision_config={
            'hidden_size': 32,
            'intermediate_size': 64, 'depth': 2, 'num_heads': 2
        },
    )
    model = AutoModel.from_config(tcfg)
    tmp = fresh_tmp_dir('tiny_qwen35_')
    model.save_pretrained(tmp)
    c = apply_overrides(cfg, {
        'model': {'model_name_or_path': str(tmp
            ), 'd_model': 32, 'quant_bits': 16,
            'gradient_checkpointing': False, 'allow_toy_backbone': False
        },
        'training': {'device': 'cpu'},
    })
    from src.backbones import HFTextBackbone
    for use_lora in (False, True):
        bb = HFTextBackbone(c, use_lora)
        bb.to('cpu')
        ids = torch.randint(1, 500, (2, 12))
        msk = torch.ones_like(ids)
        out = bb({'prompt_ids': ids, 'prompt_mask': msk})
        assert out.shape == (2, 32) and torch.isfinite(out).all()
        out.sum().backward()
        if use_lora:
            lora_ps = [p for n, p in bb.named_parameters() if '_b.weight' in n]
            assert lora_ps and any(
                p.grad is not None for p in lora_ps), 'HF LoRA no gradient'
    print(
        'Real tiny Qwen3.5 HFTextBackbone (frozen + LoRA) PASSED.', flush=True)


def _test_external_runs_branch(cfg: dict) -> None:
    import pandas as pd
    tmp = fresh_tmp_dir('ext_nwp_test_')
    pq = tmp / 'ext_nwp.parquet'
    rng = np.random.default_rng(11)
    rows = []
    tz = int(cfg['data']['utc_offset_hours'])
    for s in ['s_a', 's_b']:
        for r_i in range(40):
            run_utc = pd.Timestamp('2019-01-01 12:00:00', tz='UTC'
            ) + pd.Timedelta(days=r_i)
            run_loc = (run_utc.tz_localize(None) + pd.Timedelta(
                    hours=tz)).normalize()
            start_loc = run_loc + pd.Timedelta(days=int(
                    cfg['strategy']['run_day_offset_days']))
            start_utc = start_loc - pd.Timedelta(hours=tz)
            times = pd.date_range(
                start_utc, periods=7 * 96, freq='15min', tz='UTC')
            for j, t in enumerate(times):
                tod_h = ((j * 15) // 60) % 24
                rad = max(0.0, 800.0 * np.sin(np.pi * (
                            tod_h - 6) / 12.0)) if 6 <= tod_h <= 18 else 0.0
                rows.append({
                        'station': s, 'run_time': run_utc, 'valid_time': t,
                        'nwp_globalirrad': rad, 'nwp_directirrad': rad * 0.6,
                        'nwp_temperature': 20.0, 'nwp_humidity': 50.0,
                        'nwp_windspeed': 3.0,
                        'nwp_winddirection': 180.0, 'nwp_pressure': 1010.0
                    })
    pd.DataFrame(rows).to_parquet(pq, index=False)
    # Synthetic PVOD power on matching days for external alignment.
    pv_rows = []
    for s, cap in [('s_a', 20.0), ('s_b', 25.0)]:
        pv_rows.extend(
            {
                'station': s, 'date_time_utc': r[
                    'valid_time'], 'power': r[
                    'nwp_globalirrad'] / 1000.0 * cap, 'cap_mw': cap, **{
                    c: r[
                        c] for c in cfg[
                        'data'][
                        'nwp_columns']}} for r in rows if r['station'] == s)
    pv_pq = tmp / 'pv.parquet'
    pd.DataFrame(pv_rows).to_parquet(pv_pq, index=False)
    meta_pq = tmp / 'meta.csv'
    pd.DataFrame([
        {
            'Station_ID': 's_a',
            'Capacity': 20000,
            'PV_Technology': 'Poly-Si',
            'Panel_Size': 1.6,
            'Module': 'Pmax:300',
            'Inverters': 'Rated power:500',
            'Layout': 'modules per string:22',
            'Panel_Number': 66666,
            'Array_Tilt': 'South 33',
            'Pyranometer': 'GHI', 'Longitude': 115.0, 'Latitude': 38.0
        },
        {
            'Station_ID': 's_b',
            'Capacity': 25000,
            'PV_Technology': 'Mono-Si',
            'Panel_Size': 1.6,
            'Module': 'Pmax:300',
            'Inverters': 'Rated power:500',
            'Layout': 'modules per string:22',
            'Panel_Number': 83333,
            'Array_Tilt': 'South 35',
            'Pyranometer': 'GHI', 'Longitude': 116.0, 'Latitude': 39.0
        },
    ]).to_csv(meta_pq, index=False)
    ec = apply_overrides(cfg, {
        'paths': {'external_nwp_parquet': str(pq), 'pvod_parquet': str(
                pv_pq), 'pvod_metadata': str(meta_pq)},
        'strategy': {'full_horizon_nwp_source': 'external_runs'},
        'data': {'min_daytime_points': 5},
        'split': {
            'window_days': 7, 'pos1': 0.6, 'pos2': 0.8, 'embargo_steps': 96},
    })
    b = build_data_bundle(ec)
    assert len(b.train) >= 4 and len(
        b.test) >= 2, f'External runs dataset too small: {
        len(b.train)}, {len(b.test)}'
    print(f'External runs branch OK: train={len(b.train)} val={len(b.val
            )} test={len(b.test)}', flush=True)


def _test_v2_fixes(cfg: dict) -> None:
    """Targeted checks for the 4 v2 fixes plus gc protocol and stats."""
    import tempfile
    from src.artifacts import ArtifactReuse, config_fingerprint
    from src.config import apply_overrides as _ao
    c1 = _ao(cfg, {'estimates': {'enabled': False},
                   'metrics': {'n_boot': 0}})
    fp1 = config_fingerprint(c1)
    c2 = _ao(c1, {'training': {'learning_rate': 0.0007}})
    fp2 = config_fingerprint(c2)
    assert fp1 != fp2, 'config fingerprint must depend on lr'
    assert fp1 == config_fingerprint(_ao(c1, {'training': {'seeds': [1]}})
                                     ), 'seed must not change fingerprint'
    # Fix 5: external_runs + history must be rejected by config validation
    try:
        _ao(c1, {'strategy': {'full_horizon_nwp_source': 'external_runs'},
                 'paths': {'external_nwp_parquet': 'x.parquet'},
                 'data': {'include_history_power': True}})
    except (ValueError, KeyError):
        pass
    else:
        raise AssertionError('external_runs + history must be rejected')
    # Fix 6: random bank depends on run seed, not cfg seed
    b = make_demo_bundle(_ao(c1, {
        'split': {'window_days': 2}, 'strategy': {'infer_horizon_hours': 48},
        'model': {'d_model': 16, 'n_heads': 2, 'context_patch_len': 12,
                  'context_patch_stride': 12, 'allow_toy_backbone': True},
        'training': {'device': 'cpu'},
    }), n_days=24, n_stations=2)
    from src.demo_data import write_mock_cache_npz
    from src.utils import fresh_tmp_dir
    all_h = list(dict.fromkeys(b.train.prompt_hashes + b.val.prompt_hashes))
    cache = write_mock_cache_npz(all_h, fresh_tmp_dir('v2_mock_') /
                                 'c.npz', 32)
    cr = _ao(c1, {'model': {'d_model': 16, 'n_heads': 2,
                            'context_patch_len': 12,
                            'context_patch_stride': 12,
                            'allow_toy_backbone': True,
                            'cache_npz_path': str(cache),
                            'cache_random_init': True}})
    from src.registry import build_model_by_key
    m1 = build_model_by_key('ours', cr, 18, 8, 48, b.train.prompt_hashes,
                            run_seed=111)
    m2 = build_model_by_key('ours', cr, 18, 8, 48, b.train.prompt_hashes,
                            run_seed=222)
    b1 = m1.llm_branch._bank.detach().clone()
    b2 = m2.llm_branch._bank.detach().clone()
    assert not torch.allclose(b1, b2), 'random bank must change with seed'
    # Fix 4: reuse requires matching fingerprint; legacy artifact skipped
    tmp = fresh_tmp_dir('v2_fp_')
    ar = ArtifactReuse(c1, tmp)
    import pandas as pd
    fr = pd.DataFrame({'station': ['a'], 'day': ['2020-01-01'],
                       'slot': [0], 'y': [1.0], 'cap_mw': [2.0],
                       'lead_day': [1], 'ours_nwp': [0.5]})
    ar.save('exp1', 'ours_nwp', 1, fr, {}, cfg_fp=fp1)
    assert ar.find('exp1', 'ours_nwp', 1) is not None
    assert ar.find('exp1', 'ours_nwp', 1, expect_fp={'cfg_fp': fp2}) is None
    # legacy meta without fingerprint never reused
    mp = tmp / 'exp1_ours_nwp_s1_meta.json'
    meta = json.loads(mp.read_text(encoding='utf-8'))
    meta.pop('config_fp')
    mp.write_text(json.dumps(meta), encoding='utf-8')
    assert ar.find('exp1', 'ours_nwp', 1) is None
    # determinism flags enabled by set_seed
    from src.utils import set_seed as _ss
    _ss(7)
    assert torch.backends.cudnn.deterministic is True
    # stats helpers: Holm/BH monotonic and bounded
    from stats_v2 import _adjust_pvalues
    adj = _adjust_pvalues({'a': 0.01, 'b': 0.04, 'c': 0.03})
    for v in adj.values():
        assert 0.0 <= v['p_holm'] <= 1.0 and 0.0 <= v['p_bh'] <= 1.0
        assert v['p_holm'] >= v['p_bh'] - 1e-12
    # gc protocol rejected with history; accepted for pvod
    g = _ao(c1, {'split': {'mode': 'global_calendar'}})
    assert g['split']['mode'] == 'global_calendar'
    try:
        _ao(c1, {'split': {'mode': 'global_calendar'},
                 'data': {'include_history_power': True}})
    except ValueError:
        pass
    else:
        raise AssertionError('gc + history must be rejected')
    print('v2 fixes checks PASSED.', flush=True)


def main() -> int:
    """Run all local tests in sequence with progress reporting."""
    parser = argparse.ArgumentParser(
        description='Run pre-experiment verification suite.')
    parser.add_argument('--config', type=Path, default=_P / 'config.yaml')
    parser.add_argument(
        '--real-hf', action='store_true',
        help='Require real transformers tiny Qwen3.5 test (fail if missing).'
    )
    parser.add_argument(
        '--lint-only', action='store_true',
        help='Run static style/AST lint only (no file outputs).',
    )
    args = parser.parse_args()
    if args.lint_only:
        _check_lint()
        print('LINT PASSED (0 issues).', flush=True)
        return 0
    if args.real_hf and importlib.util.find_spec('transformers') is None:
        print(
            'ERROR: --real-hf requested but transformers is not installed.',
            flush=True
        )
        return 2

    steps = [
        ('lint_static', lambda c: _check_lint()),
        ('config_validation', _test_config),
        ('core_compat_fusion', lambda c: _test_core_compat()),
        ('site_and_prompt', _test_site_and_prompt),
        ('real_pvod_windows', _test_real_pvod_windows),
        ('lora_and_gradients', _test_lora_and_gradients),
        ('cache_and_extract_cli', _test_cache_and_extract_cli),
        ('external_runs_branch', _test_external_runs_branch),
        ('runner_demo_all_exps', _test_runner_demo),
        ('optional_real_qwen35', _test_real_hf_if_available),
        ('v2_fixes', _test_v2_fixes),
    ]
    cfg = load_config(args.config)
    t0 = time.time()
    passed = 0
    for i, (name, fn) in enumerate(steps, 1):
        ts = time.time()
        print(f'[{i}/{len(steps)}] RUN {name}', flush=True)
        try:
            fn(cfg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            el = time.time() - t0
            msg = f'[{i}/{len(steps)}] FAIL {name}: {e} (t={el:.1f}s)'
            print(msg, flush=True)
            return 1
        passed += 1
        pct = 100.0 * passed / len(steps)
        dt_s = time.time() - ts
        msg = f'[{i}/{len(steps)}] PASS {name} ({dt_s:.2f}s; {pct:.1f}%)'
        print(msg, flush=True)
    print(f'ALL {passed}/{len(steps)} TEST GROUPS PASSED in {
            time.time() - t0:.2f}s', flush=True)
    return 0


def _check_lint() -> None:
    issues = _lint_project()
    if issues:
        for msg in issues:
            print('  LINT:', msg, flush=True)
        raise AssertionError(f'Lint found {len(issues)} issues')


if __name__ == '__main__':
    sys.exit(main())
