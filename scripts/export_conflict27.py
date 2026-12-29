"""Blind reference and separate candidate packets; no generated truth labels."""
import argparse, json, random, hashlib
from pathlib import Path
import numpy as np
from taskflow.prepare import records
from taskflow.geometry_v13 import Registry
from tf20.geometry import crossing, rank
from tf20.zones import extra

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--out',required=True); p.add_argument('--skip',type=int,default=4000); p.add_argument('--records',type=int,default=12000); p.add_argument('--per-group',type=int,default=30); a=p.parse_args()
    from waymo_open_dataset.protos import scenario_pb2
    from google.protobuf.json_format import MessageToDict
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    files=sorted(f for f in Path(a.root).rglob('*') if f.is_file() and ('tfrecord' in f.name or '.record' in f.name) and ('training' in f.name or 'training' in f.parts) and all(t not in str(f) for t in ('training_20s','interactive','validation')))
    random.Random(17).shuffle(files); pools={}; count=0; seen=set()
    def trace(t):
        if len(t.states)!=91 or not all(v.valid and v.HasField('center_z') for v in t.states[10:]):return
        q=np.array([[r.center_x,r.center_y,r.center_z,r.heading,r.length,r.width,r.height] for r in t.states[10:]])
        if np.isfinite(q).all() and (q[:,4:]>0).all() and np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()>=5:return q
    for f in files:
        for raw in records(f):
            count+=1
            if count<=a.skip:continue
            s=scenario_pb2.Scenario();s.ParseFromString(raw)
            if s.scenario_id in seen:raise ValueError('duplicate scenario')
            seen.add(s.scenario_id)
            if s.current_time_index==10 and len(s.timestamps_seconds)==91 and 0<=s.sdc_track_index<len(s.tracks):
                e=trace(s.tracks[s.sdc_track_index]);reg=None
                if e is not None:
                    for j,t in enumerate(s.tracks):
                        if j==s.sdc_track_index or t.object_type!=1:continue
                        z=trace(t)
                        if z is None or np.linalg.norm(z[0,:2]-e[0,:2])>80:continue
                        hit=crossing(np.stack([e[:,:3],z[:,:3]],1),np.ones((81,2),bool))
                        group='background' if hit is None else 'height' if hit[3]>4 else 'ambiguous' if hit[3]>=2 else 'near' if hit[1]<=2 else 'far'
                        key=hashlib.sha256(f'{s.scenario_id}/{t.id}'.encode()).hexdigest(); pool=pools.setdefault(group,[])
                        if len(pool)>=a.per_group and key>=pool[-1][0]:continue
                        if reg is None:reg=Registry.scenario(s)
                        pose=np.array([e[0],z[0]]); P,Q=[reg.expand_distance(reg.starts(q[[0,1,3]],top=3),limit=65,max_paths=256)[0] for q in pose]; base=reg.candidates(P,Q); ext=extra(reg,pose,P,Q,base)
                        def pack(items):return [dict(id=list(k),point=np.asarray(v['point']).tolist(),ego_s=float(v['ego_s']),actor_s=float(v['actor_s']),score=float(v['score'])) for k,v in items.items()]
                        ref=dict(key=key,scenario_id=s.scenario_id,track=t.id,scenario=MessageToDict(s,preserving_proto_field_name=True))
                        cand=dict(key=key,scenario_id=s.scenario_id,track=t.id,stratum=group,map=pack(base),heading=pack(ext),map_rank=rank(base,hit[0]) if hit else None,heading_rank=rank(ext,hit[0]) if hit else None)
                        pool.append((key,ref,cand));pool.sort(key=lambda x:x[0]);del pool[a.per_group:]
                if reg is not None:reg.intersections.cache_clear()
            if len(seen)>=a.records:break
        if len(seen)>=a.records:break
    if len(seen)!=a.records:raise RuntimeError('insufficient records')
    import gzip
    for name,i in [('reference',1),('candidates',2)]:
        with gzip.open(out/(name+'.ndjson.gz'),'wt') as f:
            for pool in pools.values():
                for row in pool:f.write(json.dumps(row[i],allow_nan=False)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(records=len(seen),groups={k:len(v) for k,v in pools.items()},note='stratified audit sample, not population prevalence; reference first, candidates second'),indent=2))
if __name__=='__main__':main()
