"""Supplemental diagnostics, matched scenes. All differences in source SI units."""
import numpy as np,pandas as pd,sys,hashlib
from pathlib import Path
from functools import lru_cache
root,prev=map(Path,sys.argv[1:])
here=Path(__file__).parent
rows=[];seeds=[17,29,43]
@lru_cache(maxsize=10)
def data(name):
    a,_,t=name.partition(':')
    base=root/'round24' if a not in ('cut','joint','jointAdapter') else prev
    def one(s):
        f=pd.read_csv(base/'jobs'/f'{a}_{s}'/((t or 'normal')+'.csv.gz'),dtype={'key':str})
        return f.set_index(['group','key']).sort_index()
    return pd.concat([one(s) for s in seeds],keys=seeds,names=['seed'])
def stat(g,k,m,d):
    w=d.unstack('seed')
    assert list(w.columns)==seeds and not w.isna().any().any()
    v=w.mean(1).values;n=len(v)
    rng=np.random.default_rng(int(hashlib.sha256((g+k+m).encode()).hexdigest()[:8],16))
    l,u=np.quantile(np.concatenate([rng.choice(v,(500,n)).mean(1) for j in range(40)]),[.025,.975])
    r=np.sum([np.sum(abs((v*rng.choice([-1,1],(500,n))).mean(1))>=abs(v.mean())-1e-12) for j in range(40)])
    rows.append([g,k,m,n,*w.mean(),v.mean(),l,u,np.median(v),sum(v< -1e-9),sum(abs(v)<=1e-9),np.sort(v)[3:].mean(),np.sort(v)[:-3].mean(),(r+1)/20001])
for a,b,gs,ms in [
 ('goal','raw','all exit_new exit_open','ade longitudinal_bias20 brake da_pressure_abs'),
 ('instant','reactive','exit_new','ade'),('goal','instant','all','ade energy jerk'),
 ('goal','goal:alternate','exit_new new10','ade exec_at_event brake_at_event longitudinal_bias20'),
 ('goal','goal:empty','exit_new','ade longitudinal_bias20'),('goal','goal:recenter','all','ade'),
 ('bridge','bridge:noMemory','exit_new exit_open','ade longitudinal_bias20'),
 ('bridge:varyingScale','bridge:fixedScale','all','energy onset_ibs_mc_corrected'),
 ('event','event:noEvent','all exit_new exit_open','ade energy jerk'),
 ('event:posterior','event:noEvent','all exit_new exit_open','ade exec_at_event longitudinal_bias20 jerk'),
 ('event:noEvent','bridge','all exit_new','ade energy'),
 ('expo24','expo24:noResponse','moving_front tight20','ade energy jerk'),
 ('expo24','speed24','moving_front tight20','ade energy jerk'),
 ('expo24','expo24:noImpact','moving_front tight20','ade'),
 ('active24','speed24','moving_front all','ade'),
 ('bothBack','jointAdapter','all','ade energy jerk'),
 ('bothBack','jointAdapter','riskXY','cost23'),
 ('bothBack','joint','all','ade energy jerk'),('openBack','cut','all','ade energy jerk')]:
    for g in gs.split():
        for m in ms.split():
            if m=='exec_at_event' and g=='all':continue
            stat(g,a+' '+b,m,(data(a)[m]-data(b)[m]).xs(g,level='group'))
for g in ['all','risk19','riskXY']:
    for m in {'all':['ade','energy','lateral_abs20','jerk'],'risk19':['time_ibs19','brier_three'],'riskXY':['cost23']}[g]:
        x=[data(k)[m].xs(g,level='group') for k in ('cut','joint','openBack','bothBack')]
        c,j,o,t=x
        stat(g,'open_main',m,(o-c+t-j)/2)
        stat(g,'time_main',m,(j-c+t-o)/2)
df=pd.DataFrame(rows,columns='group contrast metric n s17 s29 s43 mean lo hi median better ties drop_best3 drop_worst3 p_sym'.split())
df.to_csv(here/'extra.csv',index=False)
print('extra',len(df))
