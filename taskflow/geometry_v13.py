"""Geometry retrieval probe only. Directed centerline intersections, not swept zones.
Coordinates in metres. Actor states are [x,y,yaw,...] in the same frame as lanes.
No future map/actor matching, outcome filtering, behavior tags or learned scores.
"""
import numpy as np
from collections import deque
from functools import lru_cache

def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def gaps(lane_id,occupants,focal):
    """Occupants already assigned to one corridor. Tuples (id,s,yaw_error,L,W).
    Return adjacent ordered intervals, including blocked ones and two open ends."""
    bounds=[]
    for track,s,angle,L,W in occupants:
        if track==focal:continue
        r=.5*(L*abs(np.cos(angle))+W*abs(np.sin(angle)))
        bounds.append((s,track,s-r,s+r))
    it=[(None,None,None,-np.inf)]+sorted(bounds)+[(None,None,np.inf,None)]
    return {(lane_id,l[1],r[1]):(l[3],r[2]) for l,r in zip(it,it[1:])}

class Registry:
    def __init__(self,lanes,exits):
        self.links=exits; self.lanes={}
        flat=[]
        for lid,points in sorted(lanes.items()):
            P=np.asarray(points,dtype=float)
            if len(P)<2 or not np.isfinite(P).all():continue
            if P.shape[1]==2:P=np.c_[P,np.zeros(len(P))]
            P=P[np.r_[True,np.linalg.norm(np.diff(P[:,:2],axis=0),axis=1)>1e-6]]
            if len(P)<2:continue
            d=np.diff(P,axis=0);ds=np.linalg.norm(d[:,:2],axis=1);s=np.r_[0.,ds.cumsum()]
            self.lanes[lid]=(P,d,ds,s)
            flat.append(np.column_stack((P[:-1,:2],d[:,:2]/ds[:,None],ds,s[:-1],np.full(len(d),lid))))
        if flat:
            f=np.concatenate(flat);self.p=f[:,:2];self.t=f[:,2:4];self.length=f[:,4];self.s=f[:,5]
            self.ids=np.concatenate([np.full(len(q[1]),lid,dtype=np.int64) for lid,q in self.lanes.items()])
        # Scope the cache to a scenario.
        self.intersections=lru_cache(maxsize=1024)(self._intersections)
    @classmethod
    def scenario(cls,scenario):
        lanes={};exits={}
        for f in scenario.map_features:
            if f.HasField('lane'):
                lanes[f.id]=[(p.x,p.y,p.z) for p in f.lane.polyline]
                exits[f.id]=sorted(set(f.lane.exit_lanes))
        return cls(lanes,exits)
    def starts(self,x,top=3):
        if not self.lanes:return []
        off=x[:2]-self.p;ds=(off*self.t).sum(1).clip(0,self.length)
        d=np.linalg.norm(off-self.t*ds[:,None],axis=1);align=self.t@np.array([np.cos(x[2]),np.sin(x[2])])
        j=np.flatnonzero((d<5)&(align>.5));score=d+2*(1-align);found={}
        for k in j[np.argsort(score[j],kind='stable')]:
            found.setdefault(int(self.ids[k]),float(self.s[k]+ds[k]))
            if len(found)>=top:break
        return list(found.items())
    def expand(self,starts,depth=4,limit=65.):
        # Each offset is signed distance from vehicle to lane start along a reachable path.
        queue=deque((i,-s,(i,)) for i,s in starts);out={}
        while queue:
            i,offset,path=queue.popleft()
            if offset>=limit:continue
            out.setdefault(i,[]).append((offset,path))
            if len(path)>depth:continue
            p,_,_,s=self.lanes[i]
            for j in self.links.get(i,[]):
                if j in self.lanes and j not in path:
                    bridge=np.linalg.norm(p[-1,:2]-self.lanes[j][0][0,:2])
                    queue.append((j,offset+s[-1]+bridge,path+(j,)))
        return out
    def expand_distance(self,starts,limit=65.,max_paths=128):
        """Reachable directed prefixes by distance. Return truncation explicitly.
        Preserve multiple paths to a lane. Reject cycles and missing directed edges.
        This ablation changes only traversal, not the initial assignment or angle.
        """
        from heapq import heapify, heappop, heappush
        if max_paths<1 or limit<=0:raise ValueError("invalid search budget")
        todo=[(-float(s),(i,)) for i,s in starts if i in self.lanes and -s<limit]
        heapify(todo)
        out={};expanded=0
        while todo and expanded<max_paths:
            offset,path=heappop(todo)
            i=path[-1];expanded+=1
            out.setdefault(i,[]).append((offset,path))
            p,_,_,s=self.lanes[i]
            for j in self.links.get(i,[]):
                if j not in self.lanes or j in path:continue
                bridge=np.linalg.norm(p[-1,:2]-self.lanes[j][0][0,:2])
                nxt=float(offset+s[-1]+bridge)
                if nxt<limit:heappush(todo,(nxt,path+(j,)))
        return out,bool(todo)
    def _intersections(self,i,j):
        P,V,L,S=self.lanes[i];Q,W,K,T=self.lanes[j];hits=[]
        if ((P[:,:2].max(0)<Q[:,:2].min(0))|(Q[:,:2].max(0)<P[:,:2].min(0))).any():return ()
        # Chunk the first dimension to bound memory on long map polylines.
        for a in range(0,len(V),128):
            u=V[a:a+128,None,:2];w=W[None,:,:2];det=cross(u,w)
            keep=np.abs(det)>.35*L[a:a+128,None]*K[None,:];h,k=np.where(keep)
            if not len(h):continue
            b=h+a;r=Q[k,:2]-P[b,:2];p=cross(r,W[k,:2])/det[h,k];q=cross(r,V[b,:2])/det[h,k]
            ok=(p>=-1e-7)&(p<=1+1e-7)&(q>=-1e-7)&(q<=1+1e-7)
            for m,n,t,z in zip(b[ok],k[ok],p[ok],q[ok]):
                x=P[m]+V[m]*t;y=Q[n]+W[n]*z
                if abs(x[2]-y[2])>=2:continue
                sa=float(S[m]+t*L[m]);sb=float(T[n]+z*K[n])
                if any(abs(sa-g[0])<1e-4 and abs(sb-g[1])<1e-4 for g in hits):continue
                hits.append((sa,sb,x[:2]))
        return tuple(sorted(hits,key=lambda v:v[:2]))
    def candidates(self,ego,actor,limit=65.):
        # ID does not depend on actor ordering, crop or current distance.
        result={}
        for i,paths_i in ego.items():
            for j,paths_j in actor.items():
                if i==j:continue
                a,b=sorted((i,j))
                for m,(sa,sb,xy) in enumerate(self.intersections(a,b)):
                    t,u=(sa,sb) if i==a else (sb,sa)
                    for o,pi in paths_i:
                        if not -5<=o+t<limit:continue
                        for r,pj in paths_j:
                            if not -5<=r+u<limit:continue
                            key=(a,b,m)
                            record=dict(point=xy,ego_s=o+t,actor_s=r+u,ego_path=pi,actor_path=pj,
                                        score=abs(o+t)+abs(r+u))
                            if key not in result or record['score']<result[key]['score']:result[key]=record
        return dict(sorted(result.items(),key=lambda kv:(kv[1]['score'],kv[0])))
