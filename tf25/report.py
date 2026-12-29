"""Scene-paired analysis. Effects in SI units. No pooling unfinished seeds."""
import numpy as np,pandas as pd,json
from .config import *
from tf24.report import paired,CORE
PAIRS="""openQuarter joint
openQuarter bothBack
bothBack joint
goalRead goal
goalRead goalRead:constantT
goalRead goalRead:noDamp
goalRead goalRead:half
goalRead goalRead:halfNew
goalRead goalRead:recenter
eventRead event
eventRead eventRead:noEvent
eventRead eventRead:oldMix
eventRead eventRead:emptyMix
eventRead eventRead:massOnly
eventRead:massOnly eventRead:noEvent
eventRead:posterior eventRead:noEvent
strong adapter
strong:fixedScale strong
strong:varyingScale strong:fixedScale
strong:varyingScale strong
track offset
track track:recenter
track track:noDamp
gap track
margin track
margin gap
margin margin:recenter
margin margin:noPair
boundary margin
boundary boundary:noPair
project speed
indicator project
surface speed
surface project
surface indicator
surface linear
surface surface:noImpact
surface surface:mute
surface surface:flip
surface surface:delay
surface surface:fixedGate
surface surface:moveRecipient
observedCost observed
observedCost surface
observedCost observedCost:noImpact
observedCost observedCost:flip
observedCost observedCost:delay
observedCost observedCost:mute
combo boundary
combo surface
combo combo:mute
combo combo:noImpact
combo combo:recenter
combo combo:noPair
combo combo:noTrack
combo boundary surface strong"""
PAIRS+=''.join('\n'+a+' strong' for a in MAIN[1:]+GRAD+['bothBack'])
MET='ade fde energy energy75 energy50 speed jerk jerk8 lateral_abs20 longitudinal_abs20 longitudinal_bias20 post1_5_ade post6_10_ade time_ibs19 brier_three joint19 onset_ibs_mc_corrected onset_pred onset_miss_mass onset_false_mass cost23 gap23 accel_mae jerk_peak exec_at_event brake_at_event speed_err20 pred_to_goal20'.split()
def refpath(k,s):
    return (PREV if k in ('adapter','joint') else RECENT)/f'{REFS[k]}_{s}'/'normal.csv.gz'
def refok(k,s):
    try:
        p=refpath(k,s);z=read(p.parent/'done.json')
        return p.is_file() and z['code']==code(23 if k in ('adapter','joint') else 24) and z['seed']==s and not z['smoke'] and z['arm']==REFS[k]
    except Exception:return False

def focus(dirs,out):
    if not all(('goalRead',s) in dirs for s in SEEDS):return
    z=pd.concat([pd.read_csv(dirs['goalRead',s]/'focal.csv.gz',dtype={'key':str}).assign(seed=s) for s in SEEDS])
    assert len(z)==355*5*3
    rows=[]
    for g,sel in [('new',z.label>0),('open',z.label==0),('new10',(z.label>0)&(z.tick<=10)),('open10',(z.label==0)&(z.tick<=10))]:
        for m in 'ade fde first5 next5 accel brake valid_mass speed5 jerk5'.split():
            v=z[sel].pivot(index=['key','seed','slot'],columns='path',values=m)
            if g.startswith('open'):assert np.allclose(v.true,v.null,equal_nan=True)
            for contrast in ['true online','true old','true null','true trueHalf','trueHalf null','null old']:
                a,b=contrast.split()
                w=(v[a]-v[b]).dropna().groupby(level=['key','seed']).mean().unstack('seed')
                if len(w)>1:rows.append(paired(w,None,contrast,g,m)[0])
    pd.DataFrame(rows,columns='contrast group metric n s17 s29 s43 mean lo hi median negative ties omit3'.split()).to_csv(out/'focal.csv',index=False)

def summarize(dirs,out):
    focus(dirs,out)
    sums=[];tables={};results=[];guard=[];observations=[]
    for s in SEEDS:
        for arm in ['joint','bothBack']+GRAD:
            d=dirs.get((arm,s)) if arm in GRAD else refpath(arm,s).parent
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
            if g in ('stable_risk','moving_change','mobile_confirmed','tight20','open10'):ms=['ade','energy','jerk','longitudinal_abs20']
            if not name.startswith('goalRead'):ms=[m for m in ms if not m.startswith(('speed_err','pred_to_'))]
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
