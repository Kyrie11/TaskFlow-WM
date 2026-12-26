"""Map-only support versus topology reachability and an independent heading fallback."""
import numpy as np,pandas as pd,json
from .geometry import rank
from .draw import bars

def local_ids(reg,pt):
    if not reg.lanes:return set()
    diff=pt-reg.p
    arc=(diff*reg.t).sum(1).clip(0,reg.length)
    return set(reg.ids[np.linalg.norm(diff-arc[:,None]*reg.t,axis=1)<=3.00001].tolist())

def extra(reg,pose,P,Q,baseline):
    # Add two straight heading continuations without touching map indexing or cached map-map pairs.
    # Only present pose, heading and height enter. A stationary actor's heading can be unreliable.
    ids=[min([0,*reg.lanes])-1,min([0,*reg.lanes])-2]
    def lane(row):
        x,y,z,h=row[:4]
        v=np.array([np.cos(h),np.sin(h),0.])*65
        a=np.array([x,y,z])
        return np.stack((a,a+v)),v[None,:],np.array([65.]),np.array([0.,65.])
    if not np.isfinite(pose[:,:4]).all():return baseline
    for k,row in zip(ids,pose):reg.lanes[k]=lane(row)
    try:
        # Bypass the registry LRU for transient IDs. Both map and virtual IDs restored below.
        cache=reg.intersections;reg.intersections=reg._intersections
        try:
            A={ids[0]:[(0.,(ids[0],))]};B={ids[1]:[(0.,(ids[1],))]}
            a={**reg.candidates(A,Q),**reg.candidates(P,B),**reg.candidates(A,B)}
        finally:reg.intersections=cache
    finally:
        for k in ids:del reg.lanes[k]
    # Preserve the best four unmodified. Merge remaining candidates, suppress local duplicates.
    pool=dict(list(baseline.items())[:4])
    others=list(baseline.items())[4:]+list(a.items())
    for key,r in sorted(others,key=lambda z:(z[1]['score'],z[0])):
        if any(np.linalg.norm(r['point']-g['point'])<1. for g in pool.values()):continue
        pool[key]=r
    return pool

def audit(reg,pose,P,Q,baseline,pt):
    pool=extra(reg,pose,P,Q,baseline)
    nearby=local_ids(reg,pt)
    # Intentionally future-assisted ceiling, NEVER a prediction or feature.
    ids=sorted(nearby)
    available=any(np.linalg.norm(xy-pt)<=3. for j,b in enumerate(ids) for a in ids[:j] for _,_,xy in reg.intersections(a,b))
    return dict(fallback=rank(pool,pt),pool=len(pool),map_possible=available,
                reachable_both=bool(nearby.intersection(P) and nearby.intersection(Q)),
                started=bool(P and Q),same_pair=bool(set(P)&set(Q)))

def report(rows,out):
    d=pd.DataFrame(rows);info=[];rng=np.random.default_rng(1901)
    if d.empty:
        (out/'zones.json').write_text('{"pairs":0}');return
    d=d[d.dz.lt(2)]
    for group,mask in [('all',d.gap>=0),('t10',d.anchor==10),('near',d.gap<=2),('t10_near',(d.anchor==10)&(d.gap<=2)),('within65',d.arc<65)]:
        r=d[mask];miss=r[r.n3d65==0]
        ix=pd.factorize(r.scene)[0];n=r.scene.nunique()
        for key in ['n3d65','n6d140','fallback']:
            ok=r[key].between(1,8);ref=r.n3d65.between(1,8)
            diff=ok.astype(int)-ref.astype(int);lo=hi=None
            if n>1:
                a=np.bincount(ix,weights=diff);b=np.bincount(ix)
                val=[]
                for i in range(50):
                    j=rng.integers(n,size=(20,n))
                    val.extend(a[j].sum(1)/b[j].sum(1))
                lo,hi=np.quantile(val,[.025,.975])
            info.append(dict(group=group,arm=key,scenes=n,pairs=len(r),hit1=int(r[key].eq(1).sum()),hit8=int(ok.sum()),
                anyrank=int((r[key]>0).sum()),pool=r['pool' if key=='fallback' else key+'size'].mean(),
                gained=int((ok&~ref).sum()),lost=int((ref&~ok).sum()),delta=diff.mean(),lo=lo,hi=hi,
                any_map_intersection_3m=int(r.map_possible.sum()),base_missing=len(miss),
                missing_no_start=int((~miss.started).sum()),missing_no_map=int((~miss.map_possible).sum()),
                missing_map_not_both=int((miss.map_possible&~miss.reachable_both).sum()),
                missing_map_both=int((miss.map_possible&miss.reachable_both).sum())))
    pd.DataFrame(info).to_csv(out/'zones.csv',index=False)
    (out/'zones.json').write_text(json.dumps(dict(pairs=len(d),scenes=d.scene.nunique(),
         note='positive only. all-map bound ignores role, direction, connectivity and pose reachability. missing_no_start overlaps other reasons. fallback uses current straight headings at fixed elevation.')))
    bars(out/'zones.svg','R19  |  Retrieval and heading fallback',((q['group']+' / '+q['arm'],q['hit1'],q['hit8'],q['pairs']) for q in info))
