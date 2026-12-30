"""Driver for extension experiment suites (see results_audit_cn.md)."""
import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'projects/llm_short_term_pv'))
sys.path.insert(0, str(ROOT / 'projects/llm_short_term_pv/reports/audit'))
from ext_run import run_suite, _cfg

OLD_CACHE = 'projects/llm_short_term_pv/reports/cache/qwen35_2b_prompt_cache.npz'
RICH_CACHE = 'projects/llm_short_term_pv/reports/cache/qwen35_2b_prompt_cache_rich.npz'
SPLIT_CACHE = 'projects/llm_short_term_pv/reports/cache/qwen35_2b_prompt_cache_splitvars_merged.npz'

def suite_exp1():
    entries = [
        {'label': 'patchtst', 'key': 'patchtst'},
        {'label': 'cross_var', 'key': 'cross_var'},
        {'label': 'time_llm', 'key': 'time_llm'},
        {'label': 'ours_nwp', 'key': 'ours', 'primary_label': 'ours_nwp'},
        {'label': 'ours_hist', 'key': 'ours',
         'cfg_overrides': {'data': {'include_history_power': True}}},
    ]
    return run_suite('exp1_fair_site', entries)

def suite_cache_prompt():
    entries = [
        {'label': 'cache_orig', 'key': 'ours', 'primary_label': 'cache_orig'},
        {'label': 'cache_center', 'key': 'ours',
         'cfg_overrides': {'model': {'cache_norm': 'center'}}},
        {'label': 'cache_l2', 'key': 'ours',
         'cfg_overrides': {'model': {'cache_norm': 'l2'}}},
        {'label': 'cache_center_l2', 'key': 'ours',
         'cfg_overrides': {'model': {'cache_norm': 'center_l2'}}},
        {'label': 'cache_whiten', 'key': 'ours',
         'cfg_overrides': {'model': {'cache_norm': 'whiten'}}},
        {'label': 'rich_none', 'key': 'ours',
         'cfg_overrides': {'prompt': {'kind': 'rich', 'max_text_tokens': 512},
                           'model': {'cache_npz_path': RICH_CACHE}}},
        {'label': 'rich_whiten', 'key': 'ours',
         'cfg_overrides': {'prompt': {'kind': 'rich', 'max_text_tokens': 512},
                           'model': {'cache_npz_path': RICH_CACHE,
                                     'cache_norm': 'whiten'}}},
        {'label': 'hpo_lr1e4_drop0.1', 'key': 'ours',
         'cfg_overrides': {'training': {'learning_rate': 0.0001},
                           'model': {'dropout': 0.1}}},
        {'label': 'hpo_lr1e4_drop0.1_whiten', 'key': 'ours',
         'cfg_overrides': {'training': {'learning_rate': 0.0001},
                           'model': {'dropout': 0.1, 'cache_norm': 'whiten'}}},
    ]
    return run_suite('cache_norm_prompt', entries)

def suite_split():
    cache_ov = {'model': {'cache_npz_path': SPLIT_CACHE}}
    def ov(extra):
        out = {'split': dict(extra)}
        out['model'] = {'cache_npz_path': SPLIT_CACHE}
        return out
    entries = [
        {'label': 'per_station', 'key': 'ours', 'primary_label': 'per_station',
         'cfg_overrides': ov({})},
        {'label': 'global_calendar', 'key': 'ours',
         'cfg_overrides': ov({'mode': 'global_calendar'})},
        {'label': 'stride3', 'key': 'ours',
         'cfg_overrides': ov({'window_stride_days': 3})},
        {'label': 'stride7', 'key': 'ours',
         'cfg_overrides': ov({'window_stride_days': 7})},
    ]
    return run_suite('split_sensitivity', entries)

def suite_no_llm_baselines():
    entries = [
        {'label': 'ours_full', 'key': 'ours', 'primary_label': 'ours_full'},
        {'label': 'ablation_no_llm', 'key': 'ours',
         'cfg_overrides': {'model': {'llm_mode': 'none'}}},
        {'label': 'ablation_no_site', 'key': 'ours',
         'cfg_overrides': {'site': {'use_local_features': False},
                           'prompt': {'use_site_context': False}}},
    ]
    return run_suite('ablation_recheck', entries)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True,
                    choices=['exp1', 'cache_prompt', 'split', 'ablation'])
    a = ap.parse_args()
    {'exp1': suite_exp1, 'cache_prompt': suite_cache_prompt,
     'split': suite_split, 'ablation': suite_no_llm_baselines}[a.suite]()
