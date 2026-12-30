import json, glob, os
import numpy as np, pandas as pd
root='reports/runs'
allm=pd.read_csv(f'{root}/all_seeds_metrics_overall.csv')
score=pd.read_csv(f'{root}/all_seeds_scores.csv')
runs={'20261222':['final_s20261222_exp1','final_s20261222_exp2','final_s20261222_exp3'],
      '261230':['formal_s261230'],'27':['formal_s27'],'823':['formal_s823'],'9102':['formal_s9102']}
rows=[]; diffs=[]
preds_store={}
for seed,dirs in runs.items():
    for d in dirs:
        for f in sorted(glob.glob(f'{root}/{d}/*_preds.parquet')):
            base=os.path.basename(f)
            label=base.rsplit('_s',1)[0].split('_',1)[1]
            df=pd.read_parquet(f)
            predcol=[c for c in df.columns if c not in ('station','day','slot','y','cap_mw','cs_index','lead_day')][0]
            m=(df['y'].notna())
            e=np.sqrt(np.mean(((df['y']-df[predcol])/df['cap_mw'])**2))*100
            rows.append({'seed':int(seed),'model':label,'n':len(df),'nrmse_recomp':float(e),
                         'n_unique':df[['station','day','slot']].drop_duplicates().shape[0],
                         'finite':bool(np.isfinite(df[predcol]).all()),
                         'predcol':predcol})
            preds_store[(int(seed),label)]=df.set_index(['station','day','slot'])[predcol]
rec=pd.DataFrame(rows)
mg=rec.merge(allm,on=['seed','model'],how='outer',suffixes=('_rec','_tab'))
mg['absdiff']=(mg['nrmse_recomp']-mg['nrmse_cap_pct']).abs()
print('rows',len(rec),'missing in table',mg['nrmse_cap_pct'].isna().sum(),'missing pred',mg['nrmse_recomp'].isna().sum())
print('max abs diff',mg['absdiff'].max())
print(rec.groupby('model')['n_unique'].agg(['min','max']).to_string())
print('finite all', rec['finite'].all())
# check equivalence of identical-config models per seed
for seed in range(1):
    pass
for s in [20261222,261230,27,823,9102]:
    keys=[k for k in preds_store if k[0]==s]
    lab2=[k[1] for k in keys]
    groups=[('ours_nwp','ours_full','route_cache'),('ablation_no_site',),('ablation_no_llm',)]
    for a,b,c in [('ours_nwp','ours_full','route_cache')]:
        if (s,a) in preds_store and (s,b) in preds_store and (s,c) in preds_store:
            d1=(preds_store[(s,a)]-preds_store[(s,b)]).abs().max()
            d2=(preds_store[(s,a)]-preds_store[(s,c)]).abs().max()
            print(s,'ours_nwp vs ours_full max|diff|',d1,'vs route_cache',d2)
# scoring check
print(score.head(20).to_string())
rec.to_csv('reports/audit/recomputed_vs_table.csv',index=False)
