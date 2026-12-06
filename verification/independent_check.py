"""Independent re-derivation of key numbers: does not import the project's pipeline code."""
import csv, zoneinfo, datetime as dt, random, json, hashlib
import numpy as np, pandas as pd

import os, pathlib
# Run from the project root. THESIS_RAW defaults to the raw-data subsets in data/raw (see data/README.md).
P=str(pathlib.Path(__file__).resolve().parents[1])+'/'
O=os.environ.get('THESIS_OUTPUT',P).rstrip('/')+'/'   # outputs of run_pipeline.py, default: the repository
R=os.environ.get('THESIS_RAW',P+'data/raw').rstrip('/')+'/01_ENTSOE_Origineel/'
TZ=zoneinfo.ZoneInfo('Europe/Amsterdam'); UTC=dt.timezone.utc
# (a) raw ENTSO-E, independent parser
vals={}
for y in range(2020,2024):
    path=R+f'monthly_hourly_load_values_{y}.csv'
    with open(path,encoding='utf-8-sig',errors='replace') as f:
        sep='\t' if f.readline().count('\t')>0 else ';'
    with open(path,encoding='utf-8-sig',errors='replace') as f:
        for row in csv.DictReader(f,delimiter=sep):
            if row['CountryCode'].strip()!='NL': continue
            d=row['DateShort'].strip().replace('/','-'); dd,mm,yy=d.split('-')
            hh=int(row['TimeFrom'].strip()[:2])
            vals[dt.datetime(int(yy),int(mm),int(dd),hh,tzinfo=UTC)]=float(row['Value'])
print('raw hours parsed',len(vals))
m=pd.read_csv(O+'data/model_ready_v2.csv',low_memory=False)
rng=random.Random(7); sample=rng.sample(range(len(m)),4000)
bad=0
for i in sample:
    r=m.iloc[i]
    u=dt.datetime.fromisoformat(r.target_time_utc)
    if abs(vals[u]-r.demand_mw)>1e-3: bad+=1
    loc=u.astimezone(TZ)
    if not (loc.hour==r.hour and loc.strftime('%Y-%m-%d')==r.local_date): bad+=1000
    # lag 7 and 14: same local clock hour 7/14 calendar days earlier (via local wall clock)
    for k,col in ((7,'demand_lag_7d'),(14,'demand_lag_14d'),(2,'demand_lag_2d')):
        earlier=loc.replace(tzinfo=None)-dt.timedelta(days=k)
        lu=earlier.replace(tzinfo=TZ).astimezone(UTC)
        if abs(vals[lu]-getattr(r,col))>1e-3: bad+=10
print('disagreements (should be 0):',bad,'out of',len(sample),'rows x checks')
print('test-window days', m[m.working_split=='test'].local_date.nunique(), 'pretest days', m[m.working_split=='pretest'].local_date.nunique())
# (c) validation MAE recomputation
preds=pd.read_csv(O+'results/validation/ml_predictions.csv')
sar=pd.read_csv(O+'results/validation/sarima_predictions.csv').drop(columns=['demand_mw','target_time_utc'])
preds=preds.merge(sar,on=['fold','local_date','hour'])
meta={'fold','local_date','hour','target_time_utc','demand_mw'}
models={}
for c in preds.columns:
    if c in meta: continue
    models.setdefault(c.split('|')[0],[]).append(c)
ms=pd.read_csv(O+'results/validation/model_summary.csv').set_index('model')
maxdiff=0
out=[]
for name,cols in models.items():
    fold_mae=[]
    for f,g in preds.groupby('fold'):
        y=g.demand_mw.values
        mae_each=[np.mean(np.abs(g[c].values-y)) for c in cols]
        fold_mae.append(np.mean(mae_each))
    mean=float(np.mean(fold_mae))
    d=abs(mean-ms.loc[name,'mean_fold_mae_mw']); maxdiff=max(maxdiff,d)
    out.append((name,round(mean,2),round(float(ms.loc[name,'mean_fold_mae_mw']),2)))
print('max |recomputed - reported| validation MAE:',round(maxdiff,4),'over',len(out),'models')
# (d) held-out MAE recomputation incl sub-periods
t=pd.read_csv(O+'results/test/test_predictions.csv')
scores=pd.read_csv(O+'results/test/test_scores.csv')
md={}
for c in t.columns:
    if c in meta: continue
    md.setdefault(c.split('|')[0],[]).append(c)
y=t.demand_mw.values; dates=pd.to_datetime(t.local_date)
masks={'full held-out year':np.ones(len(t),bool),'pre-break (Oct 2022-Mar 2023)':(dates<'2023-04-01').values,'post-break (Apr-Sep 2023)':(dates>='2023-04-01').values}
maxd=0
for model,cols in md.items():
    for per,mk in masks.items():
        v=np.mean([np.mean(np.abs(t[c].values[mk]-y[mk])) for c in cols])
        rep=float(scores[(scores.model==model)&(scores.period==per)].mae_mw.iloc[0])
        maxd=max(maxd,abs(v-rep))
print('max |recomputed - reported| held-out MAE:',round(maxd,4), ' models',len(md))
print('rows in held-out predictions:',len(t),'days',t.local_date.nunique(), 'min date',t.local_date.min(),'max date',t.local_date.max())
# (e) independent block bootstrap for XGBoost C->D, full year (vectorised, different code path)
def daily(cols):
    g=pd.DataFrame({'d':t.local_date,'e':np.mean([np.abs(t[c].values-y) for c in cols],axis=0)}).groupby('d').e.mean()
    return g
c=daily(md['XGBoost C']); d=daily(md['XGBoost D'])
diff=(c-d).values; n=len(diff); L=7
gen=np.random.default_rng(12345)
B=4000
starts=gen.integers(0,n-L+1,size=(B,int(np.ceil(n/L))))
idx=(starts[:,:,None]+np.arange(L)).reshape(B,-1)[:,:n]
means=diff[idx].mean(axis=1)
print('XGBoost C->D gain full year: point',round(diff.mean(),2),' 95% CI',np.round(np.percentile(means,[2.5,97.5]),1))
print('reported in table:', pd.read_csv(O+'results/test/test_pairwise_contrasts.csv').query("period=='full held-out year' and reference=='XGBoost C' and candidate=='XGBoost D'")[['mean_diff_mw','ci95_low_mw','ci95_high_mw']].round(1).values.tolist())
# (f) Freeze manifest integrity
man=json.load(open(O+'results/test/freeze_manifest.json'))
for k,v in man.items():
    f=O+v['path'] if os.path.exists(O+v['path']) else P+v['path']   # outputs live under O, docs under P
    h=hashlib.sha256(open(f,'rb').read()).hexdigest()
    print(k,'hash ok' if h==v['sha256'] else 'CHANGED since freeze')
# (g) Validation predictions contain no held-out dates; test contains no pre-test dates
print('validation max date',preds.local_date.max(),'; held-out min date',t.local_date.min())
