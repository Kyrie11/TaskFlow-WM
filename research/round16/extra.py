"""Read the extracted round25/jobs directory (no weights needed). SI units."""
import pandas as pd,numpy as np,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tf24.report import paired
from tf25.config import SEEDS
from functools import lru_cache
@lru_cache(None)
def load(arm):
    name,_,t=arm.partition(':')
    v=pd.concat([pd.read_csv(Path(sys.argv[1])/f'{name}_{s}'/((t or 'normal')+'.csv.gz'),dtype={'key':str}).assign(seed=s) for s in SEEDS])
    assert not v.duplicated(['seed','key','group']).any()
    return v.set_index(['group','key','seed']).sort_index()
rows=[]
def diff(a,b,measure,other,g):
    x,y=load(a).loc[g],load(b).loc[g]
    assert x.actors.equals(y.actors)
    name=f'{a}.{measure} - {b}.{other}'
    w=(x[measure]-y[other]).unstack('seed')
    assert w.notna().all().all()
    rows.append(paired(w,None,name,g,measure)[0])
for g in ['all','moving_front','tight20','open20','exit_new','exit_open','stable_risk']:
    for m in ['energy','onset_ibs_mc_corrected','onset_pred','onset_false_mass','onset_miss_mass']:
        for a,b,u,v in [('strong','strong','50',''),('strong','strong','50','75'),('strong','strong:fixedScale','50',''),('offset','strong','50','50'),('surface','speed','50','50'),('track','offset','50','50'),('combo','offset','50','50')]:
            diff(a,b,m+u,m+v,g)
    for a,b in [('combo','offset'),('boundary','offset'),('surface','speed'),('track','offset'),('offset','strong')]:
        for m in ['ade','jerk','longitudinal_abs20','energy','accel_mae','onset_time_mae']:diff(a,b,m,m,g)
for a in ['offset','strong','surface','speed','combo','track','margin','boundary']:
    for m in ['cost23','gap23']:diff(a,'strong',m,m,'riskXY')
out=Path(__file__).parent
pd.DataFrame(rows,columns='contrast group metric n s17 s29 s43 mean lo hi median better ties omit3'.split()).to_csv(out/'extra.csv',index=False)
for a in ('surface:mute','observedCost:mute'):
    for m in ('ade','energy','jerk'):
        np.testing.assert_allclose(load(a)[m],load('strong')[m],rtol=1.e-5,atol=1.e-6)
print('extra',len(rows))
# Per-actor compliance: did intervening on the ID actually change decoded acceleration?
z=pd.concat([pd.read_csv(Path(sys.argv[1])/f'goalRead_{seed}/focal.csv.gz',keep_default_na=False,na_values=['']).assign(seed=seed) for seed in SEEDS])
cols=['key','seed','slot']
outrows=[]
for k,g in [('new',z[z.label>0]),('open',z[z.label==0])]:
    tab=g.pivot(index=cols,columns='path',values=['valid_mass','accel','ade','brake'])
    for a in ('online','old','null','trueHalf'):
        x=tab['accel']['true']-tab['accel'][a]
        err=tab['ade']['true']-tab['ade'][a]
        tmp=pd.DataFrame(dict(delta=x,abs_acc=x.abs(),acted=(x.abs()>1e-5).astype(float),ade=err,
            mass=tab['valid_mass']['true'],other_mass=tab['valid_mass'][a],brake=tab['brake']['true']-tab['brake'][a]))
        for m in tmp.columns:
            w=tmp[m].groupby(level=['key','seed']).mean().unstack('seed')
            outrows.append(paired(w,None,'true '+a,k,m)[0])
pd.DataFrame(outrows,columns='contrast group metric n s17 s29 s43 mean lo hi median better ties omit3'.split()).to_csv(out/'compliance.csv',index=False)
