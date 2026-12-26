"""Partial and complete summaries. Never use missing seeds as replicates."""
import json,os
from pathlib import Path
import numpy as np
import pandas as pd

PAIRS="""split-geo base-off
refresh-gap base-off
gold-geo gold-gap
split-link gold-link
split-link refresh-gap
noce-off base-off
split-off contextual-off
split-off cut-off
split-off base-off
split-off rule-off
contextual-off rule-off
rule-off near-off
rule-off base-off
gold-gap gold-off
gold-gap pin-gap
gold-gap foil-gap
gold-gap refresh-gap
gold-gap base-off
gold-gap foil-gap gold-off foil-off
gold-gap pin-gap gold-off pin-off
gold-gap timed-gap
gold-link gold-gap
gold-link gold-geo
gold-link foil-link
gold-link foil-link gold-gap foil-gap
split-gap split-off
split-gap refresh-gap
split-gap base-off
split-link split-gap
split-geo split-gap
split-geo base-long
split-link split-geo
split-link base-long
split-fallback split-link
split-fallback split-geo
split-fallback base-long
split-link split-gap pin-link pin-gap
pin-link pin-gap
split-link pin-link
split-link base-off
split-gap pin-gap
refresh-gap refresh-off
base-long@base-long75 base-off@base-off75
cut-off mark-off
cut-off refresh-off
cut-off post-off
near-off base-off
near-off refresh-off
post-off refresh-off
cut-off noce-off
mark-off noce-off
cut-off near-off
cut-off base-off
contextual-off cut-off
contextual-off post-off
contextual-off near-off
contextual-off base-off
contextual-off refresh-off
contextual-off@teacher-off contextual-off@clock-off
cut-off@teacher-off cut-off@clock-off
gold-off base-off
gold-off pin-off
gold-off refresh-off
gold-off foil-off
gold-off early-off
gold-off timed-off
gold-off contextual-off
gold-off@foil-off gold-off@pin-off
post-off base-off
refresh-off base-off
base-long base-gain
base-gain base-off
history-idmem history-anymem
history-idmem history-plainmem
history-idmem history-off
history-idmem base-long
history-plainmem history-off
history-anymem history-off
memorygoal-off staticgoal-off
memorygoal-off filtered-off
memorygoal-off bounded-off
memorygoal-off pin-off
staticgoal-off bounded-off
filtered-off bounded-off
bounded-off shrink-off
mark-off@teacher-off mark-off@clock-off
mark-off@teacher-off pin-off
mark-off post-off
mark-off near-off
mark-off base-off
mark-off refresh-off
mark-off pin-off
mark-off hold-off
near-off post-off
base-long base-off
base-long base-mem
base-long base-linear
base-instant base-linear
base-instant base-off
base-long base-instant
base-delay base-long
base-delay base-off
history-tasklong history-task
history-tasklong history-off
base-off direct-off
oracle-off base-off
oracle-off coverage-off
oracle-off type-off
oracle-off flat-off
oracle-off wrong-off
oracle-off shuffle-off
oracle-off perm-off
pin-off refresh-off
hold-off refresh-off
hold-off pin-off
bounded-off fixed-off
bounded-off pin-off
fixed-off pin-off
online-off base-off
history-off online-off
history-off base-off
history-off unsup-off
unsup-off base-off
latent-off half-off
latent-off freeid-off
latent-off pin-off
latent-off base-off
base-linear base-off
base-mem base-linear
base-mem base-off
oracle-task oracle-linear wrong-task wrong-linear
oracle-task oracle-linear perm-task perm-linear
history-task history-present
post-off pin-off
post-joint pin-off
post-joint refresh-off
post-joint hold-off
post-joint pre-mem
post-joint pin-mem
pre-joint pre-mem
pre-off pin-off
post-off pre-off
post-mem post-off
post-mem pre-mem
post-mem pin-mem
pre-mem pin-mem
post-joint pre-joint
post-joint post-mem
post-mem post-off pin-mem pin-off
post-joint post-off pre-joint pre-off
base-zone base-off
base-zone base-zmask
base-zmask base-off"""
for ref in ('oracle','online','history','latent','wrong','perm','pin','unsup'):
    PAIRS+='\n'+'\n'.join(f'{ref}-{a} {ref}-{b}' for a,b in [('task','linear'),('task','present'),('task','half'),('task','off'),('linear','off'),('mem','off')])
    PAIRS+=f'\n{ref}-linear {ref}-off base-linear base-off\n{ref}-task {ref}-off base-linear base-off\n{ref}-task base-off'
PAIRS+="""
prior-off contextual-off
prior-off rule-off
prior-off soft-off
soft-off rule-off
prior-off base-off
prior-off refresh-off
prior-off@teacher-off prior-off@clock-off
prior-off@teacher-off base-off
prior-maint base-off
prior-maint prior-off
prior-maint prior-range
prior-maint refresh-maint
prior-maint pin-maint
refresh-maint refresh-off
gold-maint gold-off
gold-maint refresh-maint
gold-maint base-off
gold-maint@timed-maint gold-maint@pin-maint
gold-maint@foil-maint gold-maint@timed-maint
gold-off@timed-off gold-off@pin-off
gold-off@foil-off gold-off@timed-off
gold-maint gold-maint@foil-maint gold-off gold-off@foil-off
prior-speed prior-maint
prior-impact prior-speed
prior-impact prior-maint
prior-bound prior-impact
prior-impact base-long
prior-bound base-long
prior-shared prior-impact
prior-impact base-off
prior-shared base-off
prior-mod base-off
prior-mod prior-shared
prior-mod prior-impact
direct-off base-off"""
CI_GROUPS='random20 zone20 tight20 open20 same10 flicker old_missing contest_mobile contest_early post1_5 post6_10 front_competition front_disagree early_event late_event stable_risk contest confirmed reachable mobile_confirmed all assigned compete front moving_front other_near group_replacement group5_replacement group_reacquired group_same_front moving_change switch_compete perm_changed different shared at_shared risk5 risk10 risk19 brake accel'.split()
CI_METRICS='energy50 energy75 onset_ibs_mc_corrected onset_ibs_mc_corrected50 onset_ibs_mc_corrected75 post1_5_ade post6_10_ade onset_gap onset_noise_gap mark_hit_minus_near time_joint19 time_ibs19 joint_true19 reset_brier_corrected19 onset_false_mass onset_miss_mass joint19 soft_event19 mark_hit mark_mass lateral_abs20 longitudinal_abs20 onset_time_bias ade energy speed onset_ibs task_hit task_brier reset_brier5 reset_brier10 reset_brier19'.split()

def boot(v):
    n=len(v)
    if n<2:return None,None
    rng=np.random.default_rng(1716)
    stats=np.concatenate([v[rng.integers(n,size=(50,n))].mean(1) for _ in range(20)])
    return np.quantile(stats,[.025,.975])

def report(base,planned,sources=None):
    base=Path(base)
    records={};summary=[];config=None;missing=[]
    from functools import lru_cache
    @lru_cache(maxsize=8)
    def load(p):
        t=pd.read_csv(p,dtype={'key':str}).set_index(['group','key']).sort_index()
        if not t.index.is_unique or t.empty:raise ValueError(p)
        return t
    for tag in planned:
        root=base/tag if sources is None else sources[tag]
        if not (root/'done.json').is_file():
            missing.append(tag);continue
        c=json.loads((root/'config.json').read_text())
        fields=('panel','budget','train_ids_sha','data_sha','index_hash','code_sha','epochs','warmup','hidden','batch','eval_batch','splits','samples','lr','ce','jerk','updates','horizon','event_weight','replay')
        cfg={k:c.get(k) for k in fields}
        if config and cfg!=config:raise ValueError(f'Incompatible {tag}')
        config=cfg
        if tag!=f"{c['ref']}-{c['surface']}_{c['seed']}":raise ValueError(tag)
        trials=json.loads((root/'done.json').read_text())['trials']
        for sp in c['splits'].split(','):
            for r,s in trials:
                alt=f'{r}-{s}';p=root/f'{sp}__{alt}.csv'
                name=tag.rsplit('_',1)[0]
                if alt!=name:name+='@'+alt
                t=load(p)
                records.setdefault((sp,name),{})[c['seed']]=p
                gr=t.groupby(level=0)
                z=gr.mean();z['scenes']=gr.size();z['actors']=gr.actors.sum();z['labeled']=gr.labeled.sum()
                z['labeled_scenes']=gr.labeled.apply(lambda v:(v>0).sum())
                summary.append(z.reset_index().assign(split=sp,arm=name,seed=c['seed']))
    status={'planned':len(planned),'missing':missing,'complete':len(planned)-len(missing),'partial':bool(missing)}
    (base/'status.json').write_text(json.dumps(status,indent=2))
    if not summary:
        print('No completed jobs. See status.json and job logs.');return
    pd.concat(summary,ignore_index=True).to_csv(base/'summary.csv',index=False)
    # Preserve selected scene-level paired contrasts only (hashed SID, no trajectories).
    cluster=[]
    pairs=list(dict.fromkeys(PAIRS.splitlines()+sorted({n.split('@')[0]+' '+n for sp,n in records if '@' in n})))
    guard=[]
    rows=[]
    for sp in sorted({k[0] for k in records}):
        for pair in pairs:
            maps=[records.get((sp,k),{}) for k in pair.split()]
            seeds=sorted(set.intersection(*(set(d) for d in maps)))
            if not seeds:continue
            diffs=[];refs=[]
            for seed in seeds:
                tabs=[load(d[seed]) for d in maps]
                # Structural difference: only event models have extra risk strata.
                common=set.intersection(*(set(t.index.get_level_values(0)) for t in tabs))
                if any(any(not g.startswith('risk') and g not in ('confirmed','reachable','mobile_confirmed') for g in set(t.index.get_level_values(0))-common) for t in tabs):raise ValueError(pair)
                tabs=[t.loc[t.index.get_level_values(0).isin(common)] for t in tabs]
                if any(not t[['actors','labeled']].equals(tabs[0][['actors','labeled']]) for t in tabs):raise ValueError(pair)
                cols=sorted(set.intersection(*(set(z.columns) for z in tabs)))
                tabs=[z[cols] for z in tabs]
                d=tabs[0]-tabs[1]
                if len(tabs)==4:d=d-tabs[2]+tabs[3]
                if diffs and not d.index.equals(diffs[0].index):raise ValueError('scene mismatch')
                diffs.append(d);refs.append(tabs[1])
            for g,t in diffs[0].groupby(level=0):
                arr=np.stack([d.loc[g].values for d in diffs])
                if len(maps)==2 and g in ('all','stable_risk','moving_change','mobile_confirmed','moving_front') and len(t)>1:
                    # Ratio of paired scene means after averaging seeds, not the mean of ratios.
                    den=np.stack([e.loc[g,'ade'].values for e in refs]).mean(0)
                    num=arr[:,:,t.columns.get_loc('ade')].mean(0)
                    if den.mean()>0:
                        rng=np.random.default_rng(1819)
                        ratios=[]
                        for _ in range(20):
                            ids=rng.integers(len(t),size=(50,len(t)))
                            ratios.extend(num[ids].sum(1)/np.maximum(den[ids].sum(1),1e-12))
                        lo,hi=np.quantile(ratios,[.025,.975])
                        guard.append(dict(split=sp,contrast=pair,group=g,n=len(t),seeds=' '.join(map(str,seeds)),relative_ade=num.mean()/den.mean(),lo=lo,hi=hi,upper_below_2pct=bool(hi<.02)))
                for j,metric in enumerate(t.columns):
                    if metric in ('actors','labeled','anchor_hit','nearest_hit'):continue
                    v=arr[:,:,j]
                    if np.isnan(v).all():continue
                    if metric.startswith('task_'):v=v[:,~np.isnan(v).all(0)]
                    if not np.isfinite(v).all():raise ValueError((pair,g,metric))
                    avg=v.mean(0)
                    if g in ('tight20','zone20','same10','post1_5','post6_10','contest_mobile','contest_early','flicker','old_missing','front_competition','front_disagree','contest','early_event','late_event','all','moving_change','confirmed','mobile_confirmed','risk19','front','moving_front','group_replacement','group_reacquired') and metric in ('ade','energy','energy50','energy75','post1_5_ade','post6_10_ade','time_ibs19','lateral_abs20') and len(avg)==len(t):
                        cluster.append(pd.DataFrame(dict(split=sp,contrast=pair,group=g,metric=metric,key=t.index.get_level_values('key'),delta=avg)))
                    lo,hi=boot(avg) if metric in CI_METRICS and g in CI_GROUPS else (None,None)
                    rows.append(dict(split=sp,contrast=pair,group=g,metric=metric,n=len(avg),
                         seeds=' '.join(map(str,seeds)),delta=avg.mean(),lo=lo,hi=hi,per_seed=' '.join('%.8g'%u for u in v.mean(1))))
    pd.DataFrame(rows,columns=['split','contrast','group','metric','n','seeds','delta','lo','hi','per_seed']).to_csv(base/'paired.csv',index=False)
    if guard:pd.DataFrame(guard).to_csv(base/"guard.csv",index=False)
    if cluster:pd.concat(cluster,ignore_index=True).to_csv(base/'cluster.csv.gz',index=False,float_format='%.8g',compression={'method':'gzip','compresslevel':2})
    print(status,flush=True)
