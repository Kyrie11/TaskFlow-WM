"""Raw uncompressed WOMD Scenario TFRecord -> versioned mmap shards."""
import argparse, collections, glob, json, random, struct
from pathlib import Path
import numpy as np

def records(path):
    # TFRecord framing: uint64 length, masked CRC32C length, payload, CRC.
    try:
        import google_crc32c
    except ImportError:
        google_crc32c=None
    def check(data,crc):
        if google_crc32c is not None:
            c=google_crc32c.value(data)
            if struct.unpack('<I',crc)[0]!=(((c>>15)|(c<<17))+0xa282ead8)&0xffffffff:
                raise IOError(f'CRC mismatch: {path}')
    with open(path,'rb') as f:
        while True:
            h=f.read(12)
            if not h:return
            if len(h)!=12:raise IOError(f'Truncated header: {path}')
            n=struct.unpack('<Q',h[:8])[0]
            if n>128*1024*1024:raise IOError(f'Invalid TFRecord length {n}: {path}')
            check(h[:8],h[8:])
            data=f.read(n); crc=f.read(4)
            if len(data)!=n or len(crc)!=4:raise IOError(f'Truncated record: {path}')
            check(data,crc)
            yield data

def rotate(p,y):
    c,s=np.cos(y),np.sin(y)
    return p@np.array([[c,-s],[s,c]])

def intersections(seg,ids,z,max_z=2.):
    if len(seg)<2:return np.empty((0,2),np.float32)
    a=seg[:,0:2]; v=seg[:,2:4]-a
    i,j=np.triu_indices(len(a),1)
    u,w=v[i],v[j]; d=a[j]-a[i]
    cross=lambda x,y:x[:,0]*y[:,1]-x[:,1]*y[:,0]
    det=cross(u,w); mask=(ids[i]!=ids[j])&(abs(det)>.35*np.linalg.norm(u,axis=1)*np.linalg.norm(w,axis=1))&(abs(z[i]-z[j])<max_z)
    i,j,u,w,d,det=i[mask],j[mask],u[mask],w[mask],d[mask],det[mask]
    t=cross(d,w)/det; q=cross(d,u)/det
    p=a[i]+t[:,None]*u
    p=p[(t>=-.02)&(t<=1.02)&(q>=-.02)&(q<=1.02)]
    if not len(p):return np.empty((0,2),np.float32)
    _,idx=np.unique(np.round(p/3).astype(int),axis=0,return_index=True)
    p=p[idx]; return p[np.argsort((p*p).sum(1))].astype(np.float32)

def map_arrays(s,origin,yaw,m,k,radius=120.):
    seg=[]; ids=[]; zs=[]
    for mf in s.map_features:
        if not mf.HasField('lane'):continue
        p=np.array([(q.x,q.y,q.z) for q in mf.lane.polyline])
        if len(p)<2:continue
        if np.linalg.norm(p[:,:2]-origin,axis=1).min()>radius:continue
        # Resample by arc length, preserve bends on ~4m intervals.
        ds=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)
        ar=np.r_[0,np.cumsum(ds)]
        d=np.r_[np.arange(0,ar[-1],4.),ar[-1]]
        if len(d)<2:continue
        p=np.stack([np.interp(d,ar,p[:,i]) for i in range(3)],axis=1)
        xy=rotate(p[:,:2]-origin,yaw)
        for a,b,z in zip(xy[:-1],xy[1:],(p[:-1,2]+p[1:,2])/2):
            if np.linalg.norm(b-a)<.3 or np.linalg.norm((a+b)/2)>radius:continue
            seg.append(np.r_[a,b]); ids.append(mf.id); zs.append(z)
    lanes=np.zeros((m,4),np.float32); lane_ids=np.full(m,-1,np.int64); lm=np.zeros(m,bool)
    conflicts=np.zeros((k,2),np.float32); cm=np.zeros(k,bool)
    if seg:
        seg=np.array(seg); ids=np.asarray(ids,np.int64); zs=np.array(zs)
        idx=np.argsort(np.linalg.norm((seg[:,:2]+seg[:,2:])/2,axis=1),kind='stable')[:m]
        n=len(idx); lanes[:n]=seg[idx]; lane_ids[:n]=ids[idx]; lm[:n]=True
        pts=intersections(seg[idx],ids[idx],zs[idx])[:k]
        conflicts[:len(pts)]=pts; cm[:len(pts)]=True
    layout='junction' if cm.any() and np.linalg.norm(conflicts[cm],axis=1).min()<40 else 'corridor'
    return lanes,lane_ids,lm,conflicts,cm,layout

def convert(s,n=32,m=256,k=32,map_policy="legacy"):
    T=len(s.timestamps_seconds); c=s.current_time_index
    if T!=91 or c!=10:return None,'unexpected_clock'
    if not np.allclose(np.diff(s.timestamps_seconds),.1,atol=.002):return None,'unexpected_dt'
    if not 0<=s.sdc_track_index<len(s.tracks):return None,'missing_ego'
    ego=s.tracks[s.sdc_track_index]
    if len(ego.states)!=T or not all(st.valid for st in ego.states[c:]):return None,'ego_future_missing'
    e=ego.states[c]; origin=np.array([e.center_x,e.center_y]); yaw=e.heading
    others=[]
    for i,t in enumerate(s.tracks):
        if i==s.sdc_track_index or t.object_type!=1 or len(t.states)!=T or not t.states[c].valid:continue
        st=t.states[c]; d=np.linalg.norm(np.array([st.center_x,st.center_y])-origin)
        if d<=100:others.append((d,int(t.id),t))
    others.sort(key=lambda v:(v[0],v[1]))
    tracks=[ego]+[v[2] for v in others[:n-1]]
    x=np.zeros((T,n,6),np.float32); valid=np.zeros((T,n),bool)
    size=np.zeros((n,2),np.float32); ids=np.full(n,-1,np.int64)
    for j,t in enumerate(tracks):
        ids[j]=t.id; st=t.states[c]; size[j]=[max(.5,st.length),max(.5,st.width)]
        for i,st in enumerate(t.states):
            vals=[st.center_x,st.center_y,st.heading,st.velocity_x,st.velocity_y]
            if not st.valid or not np.isfinite(vals).all():continue
            valid[i,j]=True
            x[i,j,:2]=rotate(np.array(vals[:2])-origin,yaw)
            x[i,j,2]=np.arctan2(np.sin(st.heading-yaw),np.cos(st.heading-yaw))
            x[i,j,3]=np.hypot(st.velocity_x,st.velocity_y)
            if i and valid[i-1,j]:
                x[i,j,4]=np.clip((x[i,j,3]-x[i-1,j,3])/.1,-6,4)
                d=x[i,j,2]-x[i-1,j,2]; d=np.arctan2(np.sin(d),np.cos(d))
                x[i,j,5]=np.clip(d/(.1*max(x[i,j,3],1.)), -.22,.22) if x[i,j,3]>=1 else 0
    if not valid[c:,0].all():return None,'ego_nonfinite'
    if len(tracks)<2:return None,'no_other_vehicle'
    # Freeze the original layout definition at 256/32, even with a larger map crop.
    lanes,lane_ids,lm,conflicts,cm,layout=map_arrays(s,origin,yaw,256 if map_policy=="agent" else m,32 if map_policy=="agent" else k)
    geom=dict(lanes=lanes,lane_ids=lane_ids,lane_mask=lm,conflicts=conflicts,conflict_mask=cm)
    if map_policy=="agent":
        from .map_v11 import build
        geom=build(s,origin,yaw,x[c,valid[c],:2],m,k)
    return dict(x=x,valid=valid,size=size,ids=ids,sid=np.array(s.scenario_id),layout=np.array(layout),**geom),None

def main():
    from .data import Writer, split_for
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True);p.add_argument('--out',required=True)
    p.add_argument('--max-train-records',type=int,default=0);p.add_argument('--max-validation-records',type=int,default=0)
    p.add_argument('--agents',type=int,default=32);p.add_argument('--lanes',type=int,default=256);p.add_argument('--conflicts',type=int,default=32)
    p.add_argument('--map-policy',choices=['legacy','agent'],default='legacy');p.add_argument('--seed',type=int,default=17);p.add_argument('--holdout-layout',choices=['none','junction','corridor'],default='junction')
    a=p.parse_args()
    from waymo_open_dataset.protos import scenario_pb2
    w=Writer(a.out); counts=collections.Counter(); seen=set()
    for source,limit in [('training',a.max_train_records),('validation',a.max_validation_records)]:
        paths=sorted(str(f) for f in Path(a.root).rglob('*') if f.is_file() and ('tfrecord' in f.name or '.record' in f.name) and (source in f.name or source in f.parts) and 'training_20s' not in str(f) and 'interactive' not in str(f))
        if not paths:raise FileNotFoundError(f'No {source} TFRecords under {a.root}')
        random.Random(a.seed).shuffle(paths)
        total=0
        for path in paths:
            for data in records(path):
                if limit and total>=limit:break
                total+=1
                s=scenario_pb2.Scenario(); s.ParseFromString(data)
                if s.scenario_id in seen:counts['duplicate']+=1;continue
                seen.add(s.scenario_id)
                item,err=convert(s,a.agents,a.lanes,a.conflicts,a.map_policy)
                if err:counts[err]+=1;continue
                split=split_for(s.scenario_id,source,str(item['layout']),a.holdout_layout)
                if split is None:counts['heldout_training']+=1;continue
                w.add(split,item);counts[split]+=1
                if total%1000==0:print(source,total,dict(counts),flush=True)
            if limit and total>=limit:break
        counts[source+'_raw']=total
    manifest=w.close({'dataset':'WOMD Scenario','config':vars(a),'counts':dict(counts),'dt':.1,'anchor':10})
    print(json.dumps(manifest['counts'],indent=2))
if __name__=='__main__':main()
