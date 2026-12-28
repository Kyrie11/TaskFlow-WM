"""Report only complete three-seed panels. Every comparison gets a stable resampling stream."""
import numpy as np,pandas as pd,json
from .config import *
PAIRS="""openBack cut
bothBack joint
joint cut
bothBack openBack
bothBack joint openBack cut
raw reactive
goal instant
goal raw
instant reactive
goal instant raw reactive
goal reactive
goal goal:recenter
goal goal:noGoal
goal goal:fixedT
goal goal:empty
goal goal:pin
goal goal:alternate
bridge goal
bridge bridge:noMemory
bridge bridge:noPulse
bridge bridge:empty
bridge bridge:alternate
bridge bridge:pin
event bridge
event event:noEvent
event event:posterior
speed24 bridge
active24 speed24
expo24 bridge
expo24 speed24
expo24 active24
expo24 expo24:noImpact
expo24 expo24:flip
expo24 expo24:delay
expo24 expo24:noResponse
bridge:fixedScale bridge
bridge:varyingScale bridge:fixedScale
bridge:varyingScale bridge
adapter refresh
both adapter
new adapter
adapter copy"""
PAIRS+= ''.join('\n'+x+' '+y for x in ['reactive','goal','bridge','event','expo24','bridge:varyingScale'] for y in ['refresh','adapter','both','copy'])
MET='ade fde energy energy75 energy50 speed jerk jerk8 lateral_abs20 longitudinal_abs20 post1_5_ade post6_10_ade time_ibs19 brier_three joint19 onset_ibs_mc_corrected onset_pred onset_miss_mass onset_false_mass cost23 gap23 accel_mae jerk_peak exec_at_event brake_at_event'.split()
CORE='all exit_new new10 exit_open open10 moving_front tight20 stable_risk moving_change mobile_confirmed'.split()
def refpath(k,s):
    a,t=REFS[k].split('/')
    return PREV/f'{a}_{s}'/(t+'.csv.gz')
def refok(k,s):
    try:
        p=refpath(k,s);z=read(p.parent/'done.json')
        return p.is_file() and z['code']==code(23) and z['seed']==s and not z['smoke'] and z['arm']==REFS[k].split('/')[0]
    except Exception:return False

def paired(w,den,name,group,m):
    # w: [scene, seed]; den: [scene] for the ADE safeguard.
    assert list(w.columns)==list(SEEDS)
    a=w.mean(1).values
    n=len(a)
    if n<2 or not np.isfinite(w.to_numpy()).all():return None
    seed=int(hashlib.sha256((name+'|'+group+'|'+m).encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed)
    ids=rng.integers(n,size=(2000,n),dtype=np.int32)
    r=a[ids].mean(1)
    l,u=np.quantile(r,[.025,.975])
    guard=None
    if den is not None:
        d=den.reindex(w.index).to_numpy()
        assert np.isfinite(d).all()
        if d.mean()>0:
            ll,uu=np.quantile(r/np.maximum(d[ids].mean(1),1.e-10),[.025,.975])
            guard=[name,group,n,a.mean()/d.mean(),ll,uu,uu<.02]
    return [name,group,m,n,*w.mean(0),a.mean(),l,u,np.median(a),sum(a< -1.e-10),sum(abs(a)<=1.e-10),np.sort(a)[3:].mean() if n>3 else np.nan],guard

def summarize(dirs,out):
    sums=[];tables={};results=[];guard=[];observations=[]
    for s in SEEDS:
        for arm in ['cut','joint','modular']+GRAD:
            d=dirs.get((arm,s)) if arm in GRAD else PREV/f'{arm}_{s}'
            if not d or not (d/'grad.jsonl').is_file():continue
            for line in (d/'grad.jsonl').read_text().splitlines():
                r=json.loads(line)
                for block,v in r['values'].items():
                    observations.append([arm,s,r['epoch'],r['batch'],block,*v]+([np.nan] if len(v)==4 else []))
    pd.DataFrame(observations,columns='arm seed epoch batch block motion_norm hazard_norm open_norm cos_time cos_open'.split()).to_csv(out/'grad.csv',index=False)
    def load(key,seed,p):
        v=pd.read_csv(p,dtype={'key':str})
        assert not v.duplicated(['key','group']).any()
        allv=v[v.group=='all']
        assert len(allv)==459 and allv.actors.sum()==7330 and np.isfinite(v[['ade','energy']].to_numpy()).all()
        sums.append(v.groupby('group').mean(numeric_only=True).reset_index().assign(arm=key,seed=seed))
        tables.setdefault(key,{})[seed]=v.set_index(['group','key']).sort_index().reindex(columns=MET+['actors'])
    for (arm,s),d in dirs.items():
        for t in trials(arm):
            load(arm if t=='normal' else arm+':'+t,s,d/(t+'.csv.gz'))
    for name in REFS:
        for s in SEEDS:
            if refok(name,s):load(name,s,refpath(name,s))
    if sums:pd.concat(sums).to_csv(out/'summary.csv',index=False,float_format='%.9g')
    for name in PAIRS.splitlines():
        keys=name.split()
        if not all(set(tables.get(k,{}))==set(SEEDS) for k in keys):continue
        seq=[];refs=[]
        for s in SEEDS:
            cells=[tables[k][s] for k in keys]
            if not all(c.actors.equals(cells[0].actors) for c in cells):raise ValueError('Panel mismatch '+name)
            z=cells[0]-cells[1]
            if len(cells)==4:z=z-(cells[2]-cells[3])
            seq.append(z);refs.append(cells[1].ade)
        diffs=pd.concat(seq,keys=SEEDS,names=['seed'])
        base=pd.concat(refs,axis=1).mean(1)
        for g in CORE+['riskXY','risk19','open20','twoFront','front_disagree','old_missing','group_reacquired','flicker']:
            if g not in base.index.get_level_values(0):continue
            d=diffs.xs(g,level='group').unstack('seed')
            ms=['gap23','cost23'] if g=='riskXY' else ['time_ibs19','brier_three','joint19'] if g=='risk19' else [k for k in MET if k not in ('gap23','cost23','time_ibs19','brier_three','joint19')]
            if g not in CORE+['risk19','riskXY']:ms=['ade','energy','jerk']
            for m in ms:
                v=d[m]
                if v.isna().any().any():continue
                den=base.loc[g] if m=='ade' and len(keys)==2 and g in CORE else None
                stat=paired(v,den,name,g,m)
                if not stat:continue
                results.append(stat[0])
                if stat[1] is not None:guard.append(stat[1])
    pd.DataFrame(results,columns='contrast group metric n s17 s29 s43 mean lo hi median better ties omit3'.split()).to_csv(out/'paired.csv',index=False,float_format='%.9g')
    pd.DataFrame(guard,columns='contrast group n ratio lo hi pass2pct'.split()).to_csv(out/'guard.csv',index=False)
