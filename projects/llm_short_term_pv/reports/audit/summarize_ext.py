"""Summarize extension suites with paired bootstrap contrasts vs a chosen base."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'projects/llm_short_term_pv'))
import numpy as np, pandas as pd
from src.config import load_config
from src.metrics_eval import compute_overall

EXT = ROOT / 'projects/llm_short_term_pv/reports/extensions'

def summarize(suite, base):
    d = EXT / suite
    long = pd.read_parquet(list(d.glob('*_preds_long.parquet'))[0])
    cfg = load_config(ROOT / 'projects/llm_short_term_pv/config.yaml')
    cfg['metrics']['n_boot'] = 2000
    models = [m for m in long['model'].unique() if m != base]
    rows, cons = [], []
    for seed in sorted(long['seed'].unique()):
        sub = long[long['seed'] == seed]
        wide = sub.pivot_table(index=['station','day','slot','y','cap_mw','cs_index','lead_day'],
                               columns='model', values='pred').reset_index()
        labels = [m for m in wide.columns if m in set(sub['model'].unique())]
        tables = compute_overall(wide, labels, cfg, primary=base)
        ov = tables['overall'].copy(); ov['seed'] = seed; rows.append(ov)
        c = tables['contrasts'].copy()
        if len(c):
            c['seed'] = seed; cons.append(c)
    mdf = pd.concat(rows, ignore_index=True)
    summ = mdf.groupby('model')['nrmse_cap_pct'].agg(['mean','std','count']).reset_index()
    summ['mae_mw'] = mdf.groupby('model')['mae_mw'].mean().values
    summ['r2'] = mdf.groupby('model')['r2'].mean().values
    summ = summ.sort_values('mean')
    summ.to_csv(d / f'summary_vs_{base}.csv', index=False)
    print(f'== {suite} (base={base}) ==')
    print(summ.to_string(index=False))
    if cons:
        cdf = pd.concat(cons, ignore_index=True)
        cdf['sig'] = (cdf['ci_low_pp'] * cdf['ci_high_pp']) > 0
        cagg = cdf.groupby('contrast').agg(mean_diff_pp=('diff_pp','mean'),
                                           std_diff_pp=('diff_pp','std'),
                                           sig_seeds=('sig','sum'),
                                           n=('seed','count')).reset_index()
        cagg.to_csv(d / f'contrasts_vs_{base}.csv', index=False)
        print(cagg.to_string(index=False))
    return summ

if __name__ == '__main__':
    summarize(sys.argv[1], sys.argv[2])
