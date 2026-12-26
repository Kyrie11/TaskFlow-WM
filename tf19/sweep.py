"""Map search on real WOMD training records. No synthetic data or fitted parameters.
Read only protobuf and vectorized track geometry until a positive is found.
Use source scenarios as clusters; repeated windows do not enlarge scene count.
"""
import argparse,random,json,hashlib,os
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from taskflow.prepare import records
from taskflow.geometry_v13 import Registry
from .geometry import crossing,rank
from .draw import bars
from . import zones
BUDGETS=[(3,65),(3,100),(3,140),(6,100),(6,140)]
def scan(s,sid,counts):
    if len(s.timestamps_seconds)!=91 or s.current_time_index!=10 or not np.allclose(np.diff(s.timestamps_seconds),.1,atol=.002) or not 0<=s.sdc_track_index<len(s.tracks):
        counts['bad_clock_or_ego']+=1;return []
    ego=s.tracks[s.sdc_track_index]
    if len(ego.states)!=91:return []
    reg=None
    def trace(track):
        out=[]
        for x in track.states:
            try:has=x.HasField('center_z')
            except ValueError:has=True
            out.append([x.center_x,x.center_y,x.center_z if has else np.nan,x.heading,float(x.valid)])
        return np.array(out)
    e=trace(ego);out=[]
    for k,t in enumerate(s.tracks):
        if k==s.sdc_track_index or t.object_type!=1 or len(t.states)!=91:continue
        if not any(t.states[a].valid for a in (10,30,50)):continue
        z=trace(t)
        for a in (10,30,50):
            X=np.stack([e[a:],z[a:]],1)
            v=(X[:,:,4]>0)&np.isfinite(X[:,:,[0,1,3]]).all(2)
            if not v[0].all():continue
            dist=np.linalg.norm(X[0,0,:2]-X[0,1,:2])
            if dist>150:continue
            counts[f'pairs_{a}']+=1
            obs=crossing(X[:,:,:3],v)
            if obs is None:continue
            pt,gap,arc,dz=obs
            if reg is None:reg=Registry.scenario(s)
            starts=[reg.starts(row[[0,1,3]],top=6) for row in X[0]]
            row=dict(scene=sid,anchor=a,gap=gap,arc=arc,dz=dz,dist=dist)
            for n,m in BUDGETS:
                (P,x),(Q,y)=[reg.expand_distance(j[:n],limit=m,max_paths=256) for j in starts]
                d=reg.candidates(P,Q,limit=m)
                if (n,m)==(3,65):row.update(zones.audit(reg,X[0],P,Q,d,pt))
                name=f'n{n}d{m}'
                row[name]=rank(d,pt)
                row[name+'size']=len(d);row[name+'cut']=int(x or y)
            out.append(row)
    if reg is not None:reg.intersections.cache_clear()
    return out

def onefile(job):
    from waymo_open_dataset.protos import scenario_pb2
    path,limit,cache=job
    if cache.exists():return str(cache)
    rows=[];counts=Counter();ids=[]
    for i,raw in enumerate(records(path)):
        if i>=limit:break
        s=scenario_pb2.Scenario();s.ParseFromString(raw)
        sid=hashlib.sha256(s.scenario_id.encode()).hexdigest()[:24]
        ids.append(sid);rows.extend(scan(s,sid,counts))
    temp=cache.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(ids=ids,counts=counts,rows=rows)))
    temp.replace(cache);return str(cache)

def summary(rows,out):
    d=pd.DataFrame(rows)
    if d.empty:
        d=pd.DataFrame(columns=['scene','anchor','gap','arc','dz','dist',*[f'n{n}d{m}'+t for n,m in BUDGETS for t in ('','cut','size')]])
    z=d.dz.lt(2);summary=[];rng=np.random.default_rng(1818)
    for g,m in [('t10',z&(d.anchor==10)),('within65',z&(d.arc<65)),('65to140',z&(d.arc>=65)&(d.arc<140)),('near2s',z&(d.gap<=2)),('beyond100',z&(d.dist>100)),('allZ',z)]:
        q=d[m];ids=pd.factorize(q.scene)[0];N=q.scene.nunique()
        for n,r in BUDGETS:
            k=f'n{n}d{r}';ok=q[k].between(1,8);old=q.n3d65.between(1,8)
            diff=ok.astype(int)-old.astype(int);lo=hi=None
            if N>=2:
                a=np.bincount(ids,weights=diff);b=np.bincount(ids)
                vals=[]
                for _ in range(40):
                    ix=rng.integers(N,size=(25,N));vals.extend(a[ix].sum(1)/b[ix].sum(1))
                lo,hi=np.quantile(vals,[.025,.975])
            summary.append(dict(group=g,arm=k,pairs=len(q),scenes=N,hit1=int(q[k].eq(1).sum()),hit8=int(ok.sum()),
              recall8=ok.mean(),anyrank=int(q[k].gt(0).sum()),gained=int((ok&~old).sum()),lost=int((old&~ok).sum()),
              mean_pool=q[k+'size'].mean(),truncated=int(q[k+'cut'].sum()),delta=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(summary).to_csv(out/'sweep.csv',index=False)
    bars(out/'sweep.svg','R18   |   Fixed denominator per stratum',((r['group']+' / '+r['arm'],r['hit1'],r['hit8'],r['pairs']) for r in summary))

def main():
    from concurrent.futures import ProcessPoolExecutor
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--records',type=int,default=10000,help='0 for all standard training records')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.records<0 or a.workers<1:p.error('bad limits')
    paths=sorted(f for f in a.root.rglob('*') if f.is_file() and ('tfrecord' in f.name or '.record' in f.name) and ('training' in f.name or 'training' in f.parts) and 'training_20s' not in str(f) and 'interactive' not in str(f) and 'validation' not in str(f))
    if not paths:raise FileNotFoundError(a.root)
    random.Random(17).shuffle(paths)
    cached=a.out.parent/'sweep_cache';cached.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(b''.join(k.read_bytes() for k in [Path(__file__),Path(__file__).with_name('geometry.py'),Path(__file__).with_name('zones.py'),Path(__file__).parents[1]/'taskflow/geometry_v13.py'])).hexdigest()
    counts=Counter();rows=[];seen=set();remaining=a.records or 10**12
    with ProcessPoolExecutor(a.workers) as pool:
        for j in range(0,len(paths),a.workers):
            jobs=[]
            for f in paths[j:j+a.workers]:
                if not remaining:break
                # Count frames without protobuf decoding for a precise global budget.
                idx=cached/(hashlib.sha256(str((str(f),f.stat().st_size,f.stat().st_mtime_ns)).encode()).hexdigest()+'.count')
                if idx.exists():total=int(idx.read_text())
                else:
                    total=sum(1 for _ in records(f))
                    idx.with_suffix('.part').write_text(str(total))
                    idx.with_suffix('.part').replace(idx)
                num=min(remaining,total);remaining-=num
                key=hashlib.sha256(str((signature,str(f),f.stat().st_size,f.stat().st_mtime_ns,num)).encode()).hexdigest()
                jobs.append((f,num,cached/(key+'.json')))
            for name in pool.map(onefile,jobs):
                d=json.loads(Path(name).read_text());ids=set(d['ids'])
                if len(ids)!=len(d['ids']) or seen.intersection(ids):raise ValueError('Repeated scenario IDs; use one training mirror')
                seen.update(ids);counts.update(d['counts']);rows.extend(d['rows'])
            print('scenarios',len(seen),'crossings',len(rows),flush=True)
            if not remaining:break
    if not seen:raise RuntimeError('No records')
    summary(rows,a.out)
    zones.report(rows,a.out)
    (a.out/'sweep.json').write_text(json.dumps(dict(raw=len(seen),counts=counts,xy=len(rows),unknown_z=sum(not np.isfinite(r['dz']) for r in rows),anchors=[10,30,50],seed=17,version=signature),indent=2))
if __name__=='__main__':main()
