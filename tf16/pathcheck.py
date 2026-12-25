"""Independent weak outcome: crossing of observed xy paths. No map used to define positives."""
from collections import Counter
import numpy as np

def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def observed(x,valid):
    # Every segment belongs to a continuous visible prefix. Moving, transverse only.
    n=int(np.logical_and.accumulate(valid.all(1)).sum())
    if n<2:return None
    p=x[:n,0,:2];q=x[:n,1,:2]
    v=np.diff(p,axis=0)[:,None];w=np.diff(q,axis=0)[None]
    a=np.linalg.norm(v,axis=-1);b=np.linalg.norm(w,axis=-1)
    det=cross(v,w); ok=(a>.1)&(b>.1)&(a<5)&(b<5)&(abs(det)>.35*a*b)
    div=np.where(ok,det,1.)
    r=q[None,:-1]-p[:-1,None]
    t=cross(r,w)/div;u=cross(r,v)/div
    i,j=np.where(ok&(t>=0)&(t<=1)&(u>=0)&(u<=1))
    if not len(i):return None
    gap=abs(i+t[i,j]-j-u[i,j])*.1
    k=gap.argmin()
    return p[i[k]]+t[i[k],j[k]]*v[i[k],0],float(gap[k])

def tally(item,idx,i,variants,origin,yaw,c):
    from taskflow.prepare import rotate
    j=idx[i];x=item['x'][10:91][:,[0,j]];v=item['valid'][10:91][:,[0,j]]
    c['pairs']+=1
    outcome=observed(x,v)
    if outcome is None:return
    pt,lag=outcome
    for layer in ['xy']+(['within2s'] if lag<=2 else []):
        c[layer+'_positive']+=1
        for name,hits in variants.items():
            near=[np.linalg.norm(rotate(h['point']-origin,yaw)-pt)<=3 for h in hits.values()]
            for k in (1,8):
                c[f'{layer}_{name}_at{k}']+=int(any(near[:k]))
