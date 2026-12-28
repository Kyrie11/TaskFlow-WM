"""Paired estimates for complete seed panels. Never impute failed runs."""
import json
import pandas as pd,numpy as np
from .config import *
PAIRS="""cut joint
modular cut
modular joint
joint refresh
cut refresh
modular refresh
smallBase smallCopy
smallBase smallDirect
smallCopy smallDirect
base copy
yaw copy
base:dropTask base
copy:dropTask copy
yaw:dropYaw yaw
base:dropYaw base
base:dropGeo base
base:dropBoth base:dropGeo base:dropTask base
base:dropTask base copy:dropTask copy
dual refresh
dual:new dual
dual:new refresh
dual:new dual:newNull
dual:new dual:newOther
dual:new dual dual:newNoMaint dual:noMaint
dual:new dual dual:newNoRel dual:noRel
dual:noMaint dual
dual:noRel dual
dual:pin dual
dual:branch dual
dual:both dual:new
dual:both dual:branch dual:new dual
release dual
release release:off
release release:unweighted
level refresh
pulse refresh
pulse level
jointAdapter level
jointAdapter pulse
jointAdapter jointAdapter:newNoPulse
jointAdapter jointAdapter:newNoLevel
jointAdapter level pulse refresh
carry resetCarry
carry carry:reset
carry level
speed refresh
support speed
impact refresh
impact speed
impact support
impact impact:off
impact impact:reverse
impact impact:drop
impact impact:lag"""
METRICS='ade energy energy75 energy50 fde lateral_abs20 longitudinal_abs20 speed jerk onset_ibs_mc_corrected onset_pred onset_time_mae onset_false_mass onset_miss_mass pre_at_event exec_at_event joint19 time_ibs19 brier_three mark_hit reset_brier_corrected19 post1_5_ade post6_10_ade cost23 gap23'.split()
def summarize(out,dirs,expected_actors=7330):
    rng=np.random.default_rng(23)
    guard=[];rows=[];summ=[];focal=[];tables={};gr=[]
    for (arm,seed),d in dirs.items():
        if arm=='focal':
            focal.append(pd.read_csv(d/'focal.csv.gz').assign(seed=seed));continue
        if (d/'grad.jsonl').exists():
            for line in (d/'grad.jsonl').read_text().splitlines():
                z=json.loads(line)
                for part,v in z['values'].items():gr.append([arm,seed,z['epoch'],z['batch'],part,*v])
        for tag in TESTS.get(arm,'normal').split():
            label=arm if tag=='normal' else arm+':'+tag
            t=pd.read_csv(d/(tag+'.csv.gz'),dtype={'key':str})
            assert not t.duplicated(['group','key']).any()
            sel=t[t.group=='all']
            assert len(sel)==459 and sel.actors.sum()==expected_actors and np.isfinite(t[['ade','energy']].to_numpy()).all()
            summ.append(t.groupby('group').mean(numeric_only=True).reset_index().assign(arm=label,seed=seed))
            z=t.set_index(['group','key']).reindex(columns=METRICS+['actors'])
            tables.setdefault(label,{})[seed]=z
    def compare(name,g,m,w):
        assert list(w.columns)==list(SEEDS)
        if not len(w) or w.isna().any().any():return
        v=w.mean(1).values;n=len(v)
        lo,hi=(np.quantile(rng.choice(v,size=(2000,n)).mean(1),[.025,.975]) if n>=2 else (np.nan,np.nan))
        rows.append([name,g,m,n,*w.mean(0),v.mean(),lo,hi,np.median(v),int((v<0).sum()),int((v==0).sum()),np.sort(v)[min(3,n-1):].mean() if n>3 else np.nan])
    if summ:pd.concat(summ).to_csv(out/'summary.csv',index=False)
    if gr:pd.DataFrame(gr,columns='arm seed epoch batch block motion_norm hazard_norm open_norm cosine_motion_hazard'.split()).to_csv(out/'grad.csv',index=False)
    if len(focal)==3:
        f=pd.concat(focal)
        for g,sel in [('new',f.label>0),('open',f.label==0),('new10',(f.label>0)&(f.tick<=10)),('open10',(f.label==0)&(f.tick<=10))]:
            for m in ['ade','fde','accel','curvature']:
                p=f[sel].pivot(index=['key','slot','seed'],columns=['path','maint'],values=m)
                assert not p.isna().any().any()
                for x,y in [('true','empty'),('empty','pin'),('true','pin')]:
                    if g.startswith('open') and x=='true':continue
                    on=p[x,1]-p[y,1];off=p[x,0]-p[y,0]
                    for name,diff in [('on',on),('off',off),('interaction',on-off)]:
                        compare('focal '+x+'-'+y+' '+name,g,m,diff.groupby(level=['key','seed']).mean().unstack().sort_index(axis=1))
    for line in PAIRS.splitlines():
        keys=line.split()
        if not all(set(tables.get(k,{}))==set(SEEDS) for k in keys):continue
        byseed=[]
        for seed in SEEDS:
            q=[tables[k][seed].sort_index() for k in keys]
            assert all(t.index.equals(q[0].index) for t in q)
            assert all(t.actors.equals(q[0].actors) for t in q)
            w=q[0]-q[1]
            if len(q)==4:w=w-(q[2]-q[3])
            byseed.append(w)
        delta=pd.concat(byseed,keys=SEEDS,names=['seed'])
        for g,table in delta.groupby(level='group'):
            if g=='flicker':continue
            t=table.unstack('seed')
            if len(keys)==2 and g in ('all','moving_front','moving_change','stable_risk','mobile_confirmed','new10','exit_open') and len(t)>1:
                v=t['ade'].mean(1).droplevel('group')
                den=pd.concat([tables[keys[1]][k].loc[g,'ade'] for k in SEEDS],axis=1).mean(1).reindex(v.index)
                assert den.notna().all()
                ix=rng.integers(len(v),size=(2000,len(v)))
                ratios=v.values[ix].sum(1)/np.maximum(den.values[ix].sum(1),1.e-10)
                lo,hi=np.quantile(ratios,[.025,.975])
                guard.append([line,g,len(v),v.mean()/max(den.mean(),1.e-10),lo,hi,hi<.02])
            for m in METRICS:
                if (m in ('cost23','gap23'))!=(g=='riskXY'):continue
                if g not in ('all','risk19','riskXY','exit_new','exit_open','new10','open10','moving_front','tight20','open20') and m not in ('ade','energy'):continue
                compare(line,g,m,t[m])
    pd.DataFrame(guard,columns='contrast group n ratio lo hi pass2pct'.split()).to_csv(out/'guard.csv',index=False)
    pd.DataFrame(rows,columns='contrast group metric scenes s17 s29 s43 delta lo hi median negative equal omit_best3'.split()).to_csv(out/'paired.csv',index=False)
