"""Algebra and report-format checks only. No generated driving trajectories."""
from pathlib import Path
import tempfile,sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tf20.discovery import calc,transitions,fit,evaluate
from tf20.diagnose import controls
from tf20.report import report
from tf20.geometry import summarize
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
print('R20 algebra and report-format checks passed')
from tf20.sweep import summary,BUDGETS
from xml.etree.ElementTree import parse
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    summary([],root)
    parse(root/'sweep.svg')
    counts=[dict(scene=i,anchor=10,gap=1,arc=27,dz=0,dist=20) for i in range(3)]
    for n,r in BUDGETS:
        for i,c in enumerate(counts):
            k=f'n{n}d{r}'
            c[k]=8 if i or r>65 else 9
            c[k+'size']=9;c[k+'cut']=0
    summary(counts,root)
    t=pd.read_csv(root/'sweep.csv')
    assert (t.loc[(t.group=='allZ')&(t.arm=='n3d100'),'gained']==1).all()
    parse(root/'sweep.svg')
for k,r in [('hard',0),('soft25',.25),('soft50',.5),('soft75',.75),('carry',1)]:
    assert np.isclose(transitions(f,o,k)[0,1],.98*r)
assert np.allclose(transitions(f,o,'episode'),transitions(f,o,'hard'))
print('R20 reset and SVG checks passed')
from tf20.state import first_window,parts,masks,run
from tf20.zones import report as zone_report, extra, local_ids
from tf20.calibrate import summarize as cal_summary,GRID
from taskflow.geometry_v13 import Registry
# Array-only tests for masks, causal lag features, output schemas. No driving examples.
fs=np.ones((3,30),int);fs[0,10:]=2;fs[1,19:]=3;fs[2,14:16]=3
os=np.ones_like(fs,bool)
i,h=first_window(fs,os);assert i.tolist()==[0,1] and h.tolist()==[10,19]
assert [v.sum() for v in masks(fs,os).values()]==[2,6,14]
u=parts(d,base)[0];w=y.copy();w[:,12:]+=10
v=parts((X,w,f,o),base)[0]
for k in u:np.testing.assert_allclose(u[k][:,:13],v[k][:,:13])
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    run(d,d,np.arange(2),root)
    assert len(pd.read_csv(root/'cohort19.csv'))==72
    K=Registry({},{});positions=np.array([[0,0,0,0,1],[1,-1,0,np.pi/2,1]])
    # Geometry unit test with two static orthogonal rays and no lanes.
    assert len(extra(K,positions,{},{},{}))==1 and len(K.lanes)==0
    assert local_ids(K,np.zeros(2))==set()
    for j,x in enumerate(counts):
        x.update(n6d140=j,fallback=j,map_possible=True,pool=2,started=True,reachable_both=False)
    zone_report(counts,root);parse(root/'zones.svg')
    t=pd.DataFrame([dict(name='x',arm=j,fold=i%2,sid=i,group='all',energy=float(j),ibs=1,miss=1,false_positive=0,rate=0,observed=0,coverage_v=0,coverage_lat=0,width_v=1,width_lat=1) for i in range(4) for j in range(len(GRID))])
    cal_summary(t,root)
    assert pd.read_csv(root/'calibration.csv').energy.tolist()==[0,1,0]
print('R20 matched cohorts, causal controls, geometry and calibration aggregation passed')
from tf20.planning import evaluate as evaluate_plan
# Check only evaluation arithmetic and rejection of unequal candidate budgets.
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    pred=pd.DataFrame([(i,j,k,1-j if k=='b' else j) for i in range(2) for j in range(2) for k in ('a','b')],columns='scene candidate model pred_cost'.split())
    truth=pd.DataFrame([(i,j,k,j) for i in range(2) for j in range(2) for k in range(3)],columns='scene candidate sim_seed eval_cost'.split())
    evaluate_plan(pred,truth,'a',root)
    assert pd.read_csv(root/'planning.csv').regret.tolist()==[0,1]
    for x,y in [(pred.iloc[:-1],truth),(pred,truth.iloc[:-1])]:
        try:evaluate_plan(x,y,'a',root)
        except ValueError:continue
        raise AssertionError('Incomplete planning results accepted')
print('R20 planning schema and regret tests passed')
from tf20.release import observations,train
from tf20.panel import select
from tf20.aggregate import summarize as aggregate
# Label masks and shape fixtures only, never supplied to training or scored as driving data.
fv=np.ones((31,5),dtype=int);fv[11:,2]=0;fv[11:,3]=3
mv=np.ones_like(fv,bool);mv[12:,4]=False
xx=np.zeros((31,5,6))
a,b,c=observations(xx,mv,fv)
assert a.shape==(3,17) and list(b)==[0,1,2] and c==1
xx[11:]=900
np.testing.assert_equal(observations(xx,mv,fv)[0],a)
u=np.eye(3)
np.testing.assert_allclose(train(u,u,u).sum(1),1.)
for tr in (True,False):assert len(select(['a','b'],np.ones((2,2),int),tr)[0])==2
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    rows=[[s,'best',k,'all',p]+[v]*5 for s in (17,29) for k in ['a','b'] for p,v in zip(['MM','MC','CM','CC'],[1,2,3,4])]
    pd.DataFrame(rows,columns='seed checkpoint key group path ade lat5 lat10 lat15 lat20'.split()).to_csv(root/'curvature20.csv',index=False)
    aggregate(root)
    r=pd.read_csv(root/'factor_summary.csv')
    assert np.allclose(r.delta,[3,1,2]*5)
print('R20 competing outcomes, sampling and path attribution passed')
