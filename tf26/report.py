"""Strict matched panels, scene bootstrap after averaging seeds."""
from .config import *
import pandas as pd,numpy as np
PAIRS="""offset strong
strong strong:raw
strong:aHalf strong:raw
strong:kHalf strong:raw
strong strong:aHalf strong:kHalf strong:raw
strong:quarter strong
offset offset:raw
offset offset:noDamp
bias strong
damp strong
both bias
both damp
both bias damp strong
both offset
anchor both
anchor anchor:recenter
speed offset
project speed
cost offset
cost speed
cost project
cost fixed
cost cost:mute
cost cost:noCost
cost cost:delay
cost cost:flip
cost cost:wrong
pulse offset
pulse pulse:noPulse
joint cost
joint pulse
joint joint:mute
joint joint:noPulse
joint cost pulse offset
markGeo project
markExec markGeo
markExec cost
hybrid markExec
hybrid markGeo
hybrid cost
hybrid joint
hybrid offset
hybrid hybrid:noCost
hybrid hybrid:noExecCost
hybrid hybrid:noEventCost
hybrid hybrid:noEvent
hybrid hybrid:mute
hybrid hybrid:soft"""
MET='ade energy speed fde jerk jerk8 onset_ibs_mc_corrected onset_time_mae onset_pred onset_miss_mass onset_false_mass'.split()
def summarize(dirs,folder):
    stats=[];sums=[]
    for phase in SPLITS:
        arms=ARMS if phase=='val' else REPLICATE
        tab={}
        for arm in arms:
            for trial in trials(arm,phase):
                name=arm if trial=='normal' else arm+':'+trial
                cells=[]
                for s in SEEDS:
                    root=dirs.get((phase,arm,s))
                    if root is None:continue
                    t=pd.read_csv(root/(trial+'.csv.gz'),dtype={'key':str})
                    assert not t.duplicated(['key','group']).any()
                    q=t.groupby('group')
                    sums.append(q.mean(numeric_only=True).assign(scenes=q.size(),actors=q.actors.sum(),arm=name,seed=s,phase=phase).reset_index())
                    cells.append(t.set_index(['group','key']).sort_index())
                if len(cells)!=3:continue
                if not all(t.actors.equals(cells[0].actors) for t in cells):raise ValueError(name+' seed mismatch')
                tab[name]=cells
        for pair in PAIRS.splitlines():
            names=pair.split()
            if not set(names)<=tab.keys():continue
            base=tab[names[0]][0]
            if not all(tab[k][0].actors.equals(base.actors) for k in names):raise ValueError(pair+' panel mismatch')
            for g in base.index.unique(0):
                ms={'riskXY':['gap_mae','cost_mae','miss2','false2'],'risk19':['exit_brier','exit_ibs','mc_brier','mc_ibs','p_new','p_open'],'ego_risk':['exit_brier','exit_ibs','mc_brier','mc_ibs','p_new','p_open','ade','energy']}.get(g,MET)
                ms=[m for m in ms if all(m in tab[k][0] for k in names)]
                if not ms:continue
                def panel(k):return np.stack([t.loc[g,ms].values for t in tab[k]],1)
                a=panel(names[0])-panel(names[1])
                if len(names)==4:a-=panel(names[2])-panel(names[3])
                assert np.isfinite(a).all()
                n=len(a)
                if n<2:continue
                z=a.mean(1)
                rng=np.random.default_rng(2601)
                boot=np.concatenate([z[rng.integers(n,size=(40,n))].mean(1) for _ in range(50)])
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                for j,m in enumerate(ms):
                    stats.append([phase,pair,g,m,n,*a[:,:,j].mean(0),z[:,j].mean(),lo[j],hi[j],np.median(z[:,j]),np.sort(z[:,j])[3:].mean() if n>3 else np.nan])
    if sums:pd.concat(sums).to_csv(folder/'summary.csv.gz',index=False)
    pd.DataFrame(stats,columns='phase contrast group metric n s17 s29 s43 mean lo hi median omit3'.split()).to_csv(folder/'paired.csv.gz',index=False)
