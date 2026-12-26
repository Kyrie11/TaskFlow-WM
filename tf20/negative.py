"""Finite-window controls on raw training records. No annotations, no training labels."""
import argparse,random
from pathlib import Path
import numpy as np,pandas as pd
from .geometry import crossing,rank
from .zones import extra
from taskflow.geometry_v13 import Registry
from taskflow.prepare import records
from .draw import bars

def run(s):
    if len(s.timestamps_seconds)!=91 or s.current_time_index!=10 or not np.allclose(np.diff(s.timestamps_seconds),.1,atol=.002) or not 0<=s.sdc_track_index<len(s.tracks):return
    def trace(t):
        if len(t.states)!=91 or not all(r.valid for r in t.states[10:]):return
        if not all(r.HasField('center_z') for r in t.states[10:]):return
        q=np.array([[r.center_x,r.center_y,r.center_z,r.heading] for r in t.states[10:]])
        if np.isfinite(q).all() and np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()>=5:return q
    e=trace(s.tracks[s.sdc_track_index])
    if e is None:return
    selected={}
    for i,t in enumerate(s.tracks):
        if t.object_type!=1 or i==s.sdc_track_index:continue
        z=trace(t)
        if z is None:continue
        dist=np.linalg.norm(e[0,:2]-z[0,:2])
        if dist>80:continue
        hit=crossing(np.stack([e[:,:3],z[:,:3]],1),np.ones((81,2),bool))
        if hit is None:
            # Distinct traversed centerlines, within a finite window. Not permanent negatives.
            if np.min(np.linalg.norm(e[:,None,:2]-z[None,:,:2],axis=-1))<8:continue
            group='separated'
        elif hit[3]<2:group='cross'
        elif hit[3]>4:group='different_z'
        else:continue
        if group not in selected or dist<selected[group][0]:selected[group]=(dist,z,hit)
    if not selected:return
    reg=Registry.scenario(s)
    for group,(dist,z,hit) in selected.items():
        pose=np.array([e[0],z[0]])
        P,Q=[reg.expand_distance(reg.starts(q[[0,1,3]],top=3),limit=65,max_paths=256)[0] for q in pose]
        d=reg.candidates(P,Q);plus=extra(reg,pose,P,Q,d)
        for tag,h in [('map',d),('heading',plus)]:
            pts=list(h.values())[:8]
            close=lambda path,pt:np.linalg.norm(path[:,:2]-pt,axis=-1).min()<=3.
            occupied=any(close(e,r['point']) and close(z,r['point']) for r in pts)
            yield [group,tag,dist,int(bool(pts)),len(pts),int(occupied),
                   int(1<=rank(h,hit[0])<=8) if hit else np.nan]
    reg.intersections.cache_clear()
def main():
    from waymo_open_dataset.protos import scenario_pb2
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--records',type=int,default=2000);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    files=sorted(f for f in a.root.rglob('*') if f.is_file() and ('tfrecord' in f.name or '.record' in f.name) and ('training' in f.name or 'training' in f.parts) and 'training_20s' not in str(f) and 'interactive' not in str(f) and 'validation' not in str(f))
    random.Random(17).shuffle(files);seen=set();rows=[]
    for f in files:
        for r in records(f):
            s=scenario_pb2.Scenario();s.ParseFromString(r)
            if s.scenario_id in seen:raise ValueError('duplicate scene')
            seen.add(s.scenario_id);rows.extend(run(s))
            if len(seen)>=a.records:break
        if len(seen)>=a.records:break
    if not rows:raise RuntimeError('No usable pairs')
    t=pd.DataFrame(rows,columns='group method distance nonempty count xy_support match'.split())
    g=t.groupby(['group','method']);out=g.mean();out['scenes']=g.size();out['raw']=len(seen)
    out.to_csv(a.out/'negative20.csv')
    bars(a.out/'negative20.svg','R20 / current proposals on complete 8s tracks',((k+' '+m,int(d.xy_support.sum()),int(d.nonempty.sum()),len(d)) for (k,m),d in g))
    svg=a.out/'negative20.svg'
    svg.write_text(svg.read_text().replace('Observed transverse crossings   |   Top 1 (dark) and Top 8 (teal)   |   hits / positives   |   tolerance 3 m','Dark: both tracks within 3 m in XY   /   Teal: nonempty top 8   /   all selected pairs'))
if __name__=='__main__':main()
