"""Positive-only independent observed-path test. No raw trajectories leave the server."""
import argparse,json,random
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from taskflow.geometry_v13 import Registry
from taskflow.prepare import convert,rotate,records
from tf16.pathcheck import cross

def crossing(paths,valid):
    n=int(np.logical_and.accumulate(valid.all(1)).sum())
    if n<2:return
    p,q=paths[:n,0],paths[:n,1]
    if (p[:,:2].max(0)<q[:,:2].min(0)).any() or (q[:,:2].max(0)<p[:,:2].min(0)).any():return
    v=np.diff(p,axis=0)[:,None];w=np.diff(q,axis=0)[None]
    a=np.linalg.norm(v[...,:2],axis=-1);b=np.linalg.norm(w[...,:2],axis=-1)
    det=cross(v,w);ok=(a>.1)&(b>.1)&(a<5)&(b<5)&(abs(det)>.35*a*b)
    r=q[None,:-1]-p[:-1,None]
    t=cross(r,w)/np.where(ok,det,1);u=cross(r,v)/np.where(ok,det,1)
    ii,jj=np.where(ok&(t>=0)&(t<=1)&(u>=0)&(u<=1))
    if not len(ii):return
    gap=abs(ii+t[ii,jj]-jj-u[ii,jj])*.1
    k=gap.argmin();i=ii[k];j=jj[k]
    P=p[i]+t[i,j]*v[i,0];Q=q[j]+u[i,j]*w[0,j]
    arc=max(a[:i].sum()+t[i,j]*a[i,0],b[:,:j].sum()+u[i,j]*b[0,j])
    return P[:2],float(gap[k]),float(arc),float(abs(P[2]-Q[2]))

def rank(h,pt,tol=3):
    return next((i for i,r in enumerate(h.values(),1) if np.linalg.norm(r['point']-pt)<=tol),0)

def check(s,item,scene,rows,counts):
    ego=s.tracks[s.sdc_track_index].states[10];origin=np.array([ego.center_x,ego.center_y])
    tracks={x.id:x for x in s.tracks}
    x=item['x'][10].astype(float);x[:,:2]=rotate(x[:,:2],-ego.heading)+origin;x[:,2]+=ego.heading
    idx=np.flatnonzero(item['valid'][10])
    counts['pairs']+=len(idx)-1
    paths=np.zeros((81,len(x),3));paths[...,:2]=item['x'][10:,:,:2]
    for j in idx:
        for i,st in enumerate(tracks[item['ids'][j]].states[10:]):
            try:has=st.HasField('center_z')
            except ValueError:has=True
            paths[i,j,2]=st.center_z if has else np.nan
    reg=None
    for i in idx[1:]:
        hit=crossing(paths[:,[0,i]],item['valid'][10:,[0,i]])
        if hit is None:continue
        pt,lag,arc,dz=hit
        if reg is None:reg=Registry.scenario(s)
        aa,bb=reg.starts(x[0]),reg.starts(x[i])
        P,ta=reg.expand_distance(aa);Q,tb=reg.expand_distance(bb)
        world=rotate(pt,-ego.heading)+origin
        d=reg.candidates(P,Q)
        # All candidate ranks depend only on the visible prefix, never the outcome.
        cv=lambda h:abs(h['ego_s']/max(x[0,3],1)-h['actor_s']/max(x[i,3],1))
        eta=dict(sorted(d.items(),key=lambda z:z[1]['score']+5*cv(z[1])))
        def alt(n,dep):
            return reg.candidates(reg.expand(aa[:n],dep),reg.expand(bb[:n],dep))
        crop=item['conflict_lane_ids'][item['conflict_mask']];xy=item['conflicts'][item['conflict_mask']]
        keep={key:h for key,h in d.items() if ((crop==key[:2]).all(1)&(np.linalg.norm(xy-rotate(h['point']-origin,ego.heading),axis=1)<2)).any()}
        r=rank(d,world)
        cause='no_start' if not aa or not bb else 'empty' if not d else 'off_point' if not r else 'rank_gt8' if r>8 else 'top8'
        rows.append(dict(scene=scene,stratum='junction' if str(item['layout'])=='junction' else 'other',
          arc=arc,gap=lag,dz=dz,current=rank(alt(1,0),world),successor=rank(alt(1,4),world),
          broad=rank(alt(3,4),world),distance=r,crop=rank(keep,world),eta=rank(eta,world),
          tight=rank(d,world,1.5),loose=rank(d,world,5.),cause=cause,truncated=ta or tb,
          best=min((np.linalg.norm(h['point']-world) for h in d.values()),default=np.nan)))
    if reg is not None:reg.intersections.cache_clear()

def summarize(df,out):
    out.mkdir(exist_ok=True,parents=True)
    methods=['current','successor','broad','distance','crop','eta','tight','loose']
    rows=[];rng=np.random.default_rng(1717)
    z=df.dz.lt(2);inside=z&df.arc.lt(65)
    for group,m in [('xy',df.arc>=0),('z_unknown',df.dz.isna()),('z_excluded',df.dz>=2),('far',z&~inside),('inside',inside),('close',inside&(df.gap<=2)),('junction',inside&(df.stratum=='junction')),('other',inside&(df.stratum!='junction'))]:
        d=df[m];n=d.scene.nunique()
        ids=pd.factorize(d.scene)[0]
        sample=rng.integers(n,size=(1000,n)) if n>=2 else None
        for k in methods:
            r=d[k];ok=r.between(1,8)
            lo=hi=None
            if sample is not None:
                ratios=np.bincount(ids,weights=ok.astype(int))[sample].sum(1)/np.bincount(ids)[sample].sum(1)
                lo,hi=np.quantile(ratios,[.025,.975])
            rows.append(dict(group=group,method=k,pairs=len(d),scenes=n,hit1=int((r==1).sum()),hit8=int(ok.sum()),any_rank=int((r>0).sum()),recall8=ok.mean(),lo=lo,hi=hi))
    table=pd.DataFrame(rows);table.to_csv(out/'audit.csv',index=False)
    return dict(within=int(inside.sum()),near=int((inside&(df.gap<=2)).sum()),truncated=int(df.truncated.sum()),
     within_causes={str(k):int(v) for k,v in df[inside].cause.value_counts().items()},
     crop_unmatched=int((inside&(df.distance>0)&(df.crop==0)).sum()),xy=int(len(df)),
     unknown_z=int(df.dz.isna().sum()),warning='No negatives. Realized path crossing, not priority or response truth. 3 m tolerance, tight 1.5, loose 5. Zero rank means missing.')

def plot_optional(df,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    table=pd.read_csv(out/'audit.csv')
    z=df.dz.lt(2);inside=z&df.arc.lt(65)
    fig,ax=plt.subplots(1,3,figsize=(15,4.4),layout='constrained')
    a=table[table.group=='inside'].iloc[:6]
    for k,o,c in [('hit1',-.18,'#18344d'),('hit8',.18,'#008776')]:
        bars=ax[0].barh(np.arange(6)+o,a[k],.35,color=c,label=k)
        ax[0].bar_label(bars,padding=2)
    ax[0].set_yticks(np.arange(6),a.method);ax[0].legend();ax[0].set_title('Within 65 m, |dz| < 2 m  (n=%d)'%inside.sum())
    for k,c in zip(['no_start','empty','off_point','rank_gt8','top8'],['#84447b','#bb402e','#e89a38','#386abc','#008776']):
        d=df[z&(df.cause==k)]
        ax[1].scatter(d.arc,d.gap,label=k+' (%d)'%len(d),s=14,alpha=.75,color=c)
    ax[1].axvline(65,ls='--',color='grey');ax[1].axhline(2,ls='--',color='grey')
    ax[1].legend(fontsize=8);ax[1].set(xlabel='Longer realized arc (m)',ylabel='Arrival gap (s)',title='Distance retrieval, |dz| < 2 m')
    for m in ['distance','eta','crop']:
        a=df.loc[inside,m]
        ax[2].plot(range(1,17),[a.between(1,k).mean() for k in range(1,17)],label=m)
    ax[2].set(ylim=(0,1),xlabel='Rank budget K',ylabel='Positive-only recall',title='Observed crossings within scope')
    ax[2].legend();fig.savefig(out/'geometry.png',dpi=165);plt.close(fig)

def main():
    from waymo_open_dataset.protos import scenario_pb2
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--out',type=Path);p.add_argument('--records',type=int)
    a=p.parse_args()
    files=sorted(str(f) for f in a.root.rglob('*') if f.is_file() and ('tfrecord' in f.name or '.record' in f.name) and ('training' in f.name or 'training' in f.parts) and 'training_20s' not in str(f) and 'interactive' not in str(f))
    if not files:raise FileNotFoundError(a.root)
    random.Random(17).shuffle(files);rows=[];seen=set();counts=Counter()
    for path in files:
        for raw in records(path):
            if counts['raw']>=a.records:break
            counts['raw']+=1;s=scenario_pb2.Scenario();s.ParseFromString(raw)
            if s.scenario_id in seen:counts['duplicate']+=1;continue
            seen.add(s.scenario_id)
            item,why=convert(s,32,512,64,'agent')
            if why:counts[why]+=1;continue
            check(s,item,counts['raw'],rows,counts)
            if counts['raw']%200==0:print(counts,len(rows),flush=True)
        if counts['raw']>=a.records:break
    if not counts['pairs']:raise RuntimeError('No valid pairs')
    frame=pd.DataFrame(rows,columns='scene stratum arc gap dz current successor broad distance crop eta tight loose cause truncated best'.split())
    a.out.mkdir(exist_ok=True,parents=True)
    frame.to_csv(a.out/'positive_local.csv',index=False)
    info=summarize(frame,a.out)
    print(info);(a.out/'geometry.json').write_text(json.dumps(dict(counts=counts,**info),indent=2))
    from .draw import bars
    table=pd.read_csv(a.out/'audit.csv')
    bars(a.out/'geometry.svg','R18   |   Scope and candidate retrieval',((f'{r.group} / {r.method}',r.hit1,r.hit8,r.pairs) for r in table.itertuples() if r.group in ('inside','close','far') and r.method not in ('tight','loose')))
    try:plot_optional(frame,a.out)
    except Exception as e:print('Optional PNG skipped, CSV/JSON/SVG saved',repr(e))
if __name__=='__main__':main()
