"""Agent-aware map crop, directed arc coordinates and path-pair conflict IDs.
Uses only anchor-time positions. Keeps the legacy layout label for matched splits.
"""
import numpy as np
from .prepare import rotate,intersections,map_arrays

def build(s,origin,yaw,positions,m,k,radius=130.):
    seg=[]; ids=[]; zs=[]; starts=[]
    for mf in s.map_features:
        if not mf.HasField('lane'):continue
        p=np.array([(q.x,q.y,q.z) for q in mf.lane.polyline])
        if len(p)<2:continue
        ds=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1); ar=np.r_[0,np.cumsum(ds)]
        keep=np.r_[True,np.diff(ar)>1e-5];p=p[keep];ar=ar[keep]
        if len(ar)<2:continue
        d=np.r_[np.arange(0,ar[-1],4.),ar[-1]]; p=np.stack([np.interp(d,ar,p[:,i]) for i in range(3)],1)
        xy=rotate(p[:,:2]-origin,yaw)
        for i,(a,b,z) in enumerate(zip(xy[:-1],xy[1:],(p[:-1,2]+p[1:,2])/2)):
            if np.linalg.norm(b-a)<.3 or np.linalg.norm((a+b)/2)>radius:continue
            seg.append(np.r_[a,b]);ids.append(mf.id);zs.append(z);starts.append(d[i])
    lanes=np.zeros((m,4),np.float32); lane_ids=np.full(m,-1,np.int64); lm=np.zeros(m,bool); ls=np.zeros(m,np.float32)
    conflicts=np.zeros((k,2),np.float32);cm=np.zeros(k,bool);ci=np.full((k,2),-1,np.int64)
    if seg:
        seg=np.asarray(seg); ids=np.asarray(ids,np.int64);zs=np.asarray(zs);starts=np.asarray(starts)
        a=seg[:,:2];d=seg[:,2:]-a; r=positions[:,None]-a[None]
        t=np.clip((r*d[None]).sum(-1)/np.maximum((d*d).sum(-1),1e-6)[None],0,1)
        dist=np.linalg.norm(r-t[...,None]*d,axis=-1)
        # Round robin closest segments per observed vehicle, then fill by nearest actor.
        nreserve=min(8,max(1,m//max(1,len(positions))))
        order=np.argsort(dist,axis=1,kind='stable')[:,:nreserve].T.ravel();rank=np.argsort(dist.min(0),kind='stable')
        idx=np.array(list(dict.fromkeys(np.r_[order,rank].tolist()))[:m],dtype=int)
        n=len(idx); lanes[:n]=seg[idx];lane_ids[:n]=ids[idx];lm[:n]=True;ls[:n]=starts[idx]
        a=seg[idx,:2];u=seg[idx,2:]-a; i,j=np.triu_indices(n,1);v,w=u[i],u[j];d=a[j]-a[i]
        cross=lambda x,y:x[:,0]*y[:,1]-x[:,1]*y[:,0]
        det=cross(v,w);ok=(ids[idx[i]]!=ids[idx[j]])&(abs(det)>.35*np.linalg.norm(v,axis=1)*np.linalg.norm(w,axis=1))&(abs(zs[idx[i]]-zs[idx[j]])<2)
        i,j,v,w,d,det=i[ok],j[ok],v[ok],w[ok],d[ok],det[ok]
        t=cross(d,w)/det;q=cross(d,v)/det;ok=(t>=-.02)&(t<=1.02)&(q>=-.02)&(q<=1.02)
        pts=a[i]+t[:,None]*v;pts=pts[ok];pairs=np.sort(np.stack((ids[idx[i[ok]]],ids[idx[j[ok]]]),1),1)
        if len(pts):
            # Deduplicate by pair AND position; distinct crossing paths retain identities.
            _,ii=np.unique(np.column_stack((np.round(pts/3).astype(np.int64),pairs)),axis=0,return_index=True)
            score=np.linalg.norm(positions[:,None]-pts[ii][None],axis=-1).min(0);ii=ii[np.argsort(score,kind='stable')[:k]]
            conflicts[:len(ii)]=pts[ii];ci[:len(ii)]=pairs[ii];cm[:len(ii)]=True
    return dict(lanes=lanes,lane_ids=lane_ids,lane_mask=lm,lane_s=ls,conflicts=conflicts,conflict_mask=cm,conflict_lane_ids=ci,map_total_segments=np.array(len(seg),np.int64))
