"""Algebra and report-format checks only. No generated driving trajectories."""
from pathlib import Path
import tempfile,sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tf17.discovery import calc,transitions,fit,evaluate
from tf17.diagnose import controls
from tf17.report import report
from tf17.geometry import summarize
# Likelihood normalization: zero shift gives the same density for all reset schedules.
f=np.array([[1,1,2,2,0,1]*5,[2,1,1,1,1,2]*5])
o=np.ones_like(f,bool);y=np.linspace(-1,1,60).reshape(2,30)
X=np.zeros((2,30,6));X[...,0]=1;X[...,3]=f>0
d=(X,y,f,o);base=controls(d)
params={k:np.zeros(3) for k in ['base','carry','episode','iid','placebo','slow']}
scores=[calc(d,base,t,k)[0] for k,t in params.items() if k!='base']
for row in scores:np.testing.assert_allclose(row,scores[0])
np.testing.assert_allclose(transitions(f,o,'episode').sum(1),transitions(f,o,'placebo').sum(1))
assert np.isfinite(fit(d,base,'episode')).all()
json.dumps(evaluate(d,np.arange(2),np.array([2,1]),base,params,{}),allow_nan=False)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    report(root,['missing'])
    for r in ('mark','near','post','pin'):
        p=root/(r+'-off_17');p.mkdir()
        (p/'config.json').write_text(json.dumps(dict(ref=r,surface='off',splits='val',seed=17)))
        (p/'done.json').write_text(json.dumps({'trials':[[r,'off']]}))
        rows=[]
        for g in ['all']+(['risk19'] if r!='pin' else [])+(['confirmed'] if r in ('mark','near') else []):
            for k in ['a','b']:
                v=dict(key=k,group=g,actors=1,labeled=0,ade=float(r=='mark'))
                if r in ('mark','near'):v['mark_hit']=1 if g=='confirmed' else np.nan
                rows.append(v)
        pd.DataFrame(rows).to_csv(p/('val__'+r+'-off.csv'),index=False)
    report(root,[p.name for p in root.iterdir() if p.is_dir()])
    z=pd.read_csv(root/'paired.csv')
    assert z.loc[(z.metric=='ade')&(z.contrast=='mark-off pin-off'),'delta'].item()==1
    assert (root/'cluster.csv.gz').exists()
    # Aggregated bin counters, no XY paths.
    t=pd.DataFrame([dict(scene=i,stratum='other',arc=10,gap=i,dz=1,cause='top8',truncated=False,**{k:1 for k in 'current successor broad distance crop eta tight loose'.split()}) for i in [1,2,3]])
    assert summarize(t,root)['near']==2
print('R17 algebra and report-format checks passed')
