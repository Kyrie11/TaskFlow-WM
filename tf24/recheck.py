"""Audit 23 from the separated jobs + report, using actual records only."""
import json,sys,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from tf23.config import ARMS, SEEDS, TESTS, code
from tf23.report import summarize
def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    meta=json.loads((root/'bundle.json').read_text())
    assert meta['code']==code(23) and not meta['partial']
    jobs={(a,s):root/'jobs'/f'{a}_{s}' for a in ARMS for s in SEEDS}
    missing=[k for k,v in jobs.items() if not (v/'done.json').is_file()]
    assert missing in ([],[('focal',29)]),missing
    print('absent',missing)
    jobs={k:v for k,v in jobs.items() if k not in missing}
    for (a,s),p in jobs.items():
        z=json.loads((p/'done.json').read_text());assert (z['arm'],z['seed'],z['code'],z['smoke'])==(a,s,code(23),False)
    with tempfile.TemporaryDirectory() as tmp:
        summarize(Path(tmp),jobs)
        for file in ['summary','guard','grad','paired']:
            old=pd.read_csv(root/(file+'.csv'));new=pd.read_csv(Path(tmp)/(file+'.csv'))
            keys={'summary':['arm','seed','group'],'guard':['contrast','group'],'grad':['arm','seed','epoch','batch','block'],'paired':['contrast','group','metric']}[file]
            if file=='paired' and missing:old=old[~old.contrast.str.startswith('focal ')]
            # Missing focal panels consume no bootstrap draws in tf23.report, shifting the stream.
            # Compare all deterministic outputs, then independently re-bootstrap key endpoints.
            def clean(x):return x.drop(columns=['hi','lo','pass2pct','negative','equal'],errors='ignore').set_index(keys).sort_index().sort_index(axis=1)
            pd.testing.assert_frame_equal(clean(old),clean(new),rtol=1e-6,atol=1e-9)
            print(file,len(old),'point estimates reproduced',flush=True)
    rng=np.random.default_rng(240)
    stats=[]
    def row(g,arm,m,v):
        assert v.shape[1] in (2,3) and not v.isna().any().any()
        x=v.mean(1).values*1000
        lo,hi=np.quantile(np.concatenate([rng.choice(x,(500,len(x))).mean(1) for i in range(40)]),[.025,.975])
        p=sum((abs((x*rng.choice([-1,1],(500,len(x)))).mean(1))>=abs(x.mean())-1e-11).sum() for k in range(100)) if len(x)<=150 else None
        stats.append([g,arm,m,len(x),*(1000*v.mean(0).reindex(SEEDS)),x.mean(),lo,hi,np.median(x),(x<0).sum(),(x==0).sum(),np.sort(x)[3:].mean(),None if p is None else (p+1)/50001])
    keys=['jointAdapter','refresh','level','dual','dual:new','dual:both','dual:branch','dual:newNoMaint','dual:noMaint','dual:newOther','dual:newNull','impact','impact:drop','impact:reverse','speed','impact:off','cut','joint','modular','release','copy','base']
    group='all new10 exit_new exit_open open10 moving_front tight20 riskXY moving_change stable_risk'.split()
    cols='ade energy fde lateral_abs20 longitudinal_abs20 jerk cost23'.split()
    def data(k,s):
        a,_,t=k.partition(':')
        f=pd.read_csv(jobs[a,s]/((t or 'normal')+'.csv.gz'),usecols=['key','group',*cols],dtype={'key':str})
        return f[f.group.isin(group)].set_index(['group','key']).sort_index()
    tabs={k:pd.concat([data(k,s) for s in SEEDS],keys=SEEDS,names=['seed']) for k in keys}
    for contrast,gs in [('jointAdapter refresh',group[:5]),('dual:both refresh',group[:5]),('dual:new jointAdapter',group[:5]),('dual:both jointAdapter',group[:5]+['moving_change','stable_risk']),('dual:new dual dual:newNoMaint dual:noMaint',group[1:3]),('dual:new dual:newOther',group[1:3]),('dual:new dual:newNull',group[1:3]),('dual:branch dual',group[1:3]),('jointAdapter level',group[1:3]),('impact speed',group[5:7]),('impact impact:drop',group[5:7]),('impact impact:reverse',group[5:7]),('impact impact:off',group[5:7]),('release dual',group[3:5]),('cut joint',['all']),('modular cut',['all']),('jointAdapter copy',['all']),('jointAdapter base',['all'])]:
        d=[tabs[x] for x in contrast.split()]
        w=d[0]-d[1]
        if len(d)>2:w=w-d[2]+d[3]
        for g in gs:
            for m in (cols[:5] if len(gs)>3 else cols[:2]):row(g,contrast,m,w.xs(g,level='group')[m].unstack('seed'))
        if len(gs)>3:row('riskXY',contrast,'cost23',w.xs('riskXY',level='group').cost23.unstack('seed'))
    f=pd.concat([pd.read_csv(jobs['focal',s]/'focal.csv.gz').assign(seed=s) for s in SEEDS if ('focal',s) in jobs])
    assert len(f)==355*6*(3-len(missing))
    for g,sel in [('new',f.label>0),('new10',(f.label>0)&(f.tick<=10)),('open',f.label==0),('open10',(f.label==0)&(f.tick<=10))]:
        v=f[sel].pivot(index=['key','slot','seed'],columns=['path','maint'],values=['ade','accel','fde','curvature'])
        a,b=('true','empty') if g.startswith('new') else ('empty','pin')
        def agg(d):return d.groupby(level=['key','seed']).mean().unstack()
        for m in ('ade','fde','accel','curvature'):
            d=v[m,a,1]-v[m,b,1];off=v[m,a,0]-v[m,b,0]
            if g.startswith('open'):assert np.allclose(v[m,'true',1],v[m,'empty',1])
            assert np.max(abs(v[m,'empty',1]-v[m,'empty',0]))<1e-5
            for n,q in [('on',d),('off',off),('interaction',d-off),('absInteraction',abs(d-off))]:
                row(g,'focal '+n,m,agg(q))
        aa=v['accel',a,1]-v['accel',a,0] if a=='true' else v['accel',b,1]-v['accel',b,0]
        print(g,'nonzero first acceleration by seed',aa.abs().gt(1.e-5).groupby(level='seed').sum().tolist(),'of',len(v)//(3-len(missing)))
    pd.DataFrame(stats,columns='group contrast metric n s17 s29 s43 mean lo hi median neg ties omit3 symmetry'.split()).to_csv(out/'paired24.csv',index=False)
    rows=[]
    for a in ('impact','impact:drop','impact:reverse','speed','support','release','jointAdapter'):
        k,_,t=a.partition(':')
        for seed in SEEDS:
            z=pd.read_csv(jobs[k,seed]/((t or 'normal')+'.csv.gz'))
            for g in ('moving_front','tight20','exit_open','exit_new'):
                s=z[z.group==g].mean(numeric_only=True)
                vals=[s.get('drive_'+v,np.nan)/max(s.get('share_'+v,0),1e-12) for v in ['worse','better','unchanged']]
                rows.append([a,seed,g,s.abs23,s.gate23,*vals])
    pd.DataFrame(rows,columns='arm seed group abs gate worse better unchanged'.split()).to_csv(out/'actuation.csv',index=False)
    print('audit complete')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
