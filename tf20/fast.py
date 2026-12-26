"""Algebraic subsets of the v11/v12 probes. No cross-tick state cache."""
import torch
from taskflow.features import dot,unit
from taskflow.physics import step
from taskflow.exposure_v12 import shared_zone

def zone(x,valid,b,g,mask):
    p=x[...,:2];t=g['t'];v=x[...,3];e=x[:,0];ev=v[:,0:1]
    point,ok,_=shared_zone(x,valid,b,g)
    vis=step(e,e[...,4:6],dt=1.,substeps=10)
    vv=vis[:,None,3]
    gate=ok&(ev>1)&(vv>1)&(v>1)
    if mask:return gate.float(),torch.stack((torch.ones_like(v),v*0),-1)
    h=unit(x[...,2]);ref=p[:,0:1]+h[:,0:1]*ev[...,None]
    s0=dot(point-ref,t[:,0:1]);s1=dot(point-vis[:,None,:2],t[:,0:1])
    sa=dot(point-(p+h*v[...,None]),t)
    a=(s0/ev.clamp_min(1)).clamp(-10,10);c=(s1/vv.clamp_min(1)).clamp(-10,10)
    ta=(sa/v.clamp_min(1)).clamp(-10,10);L=b['size'][...,0]+4
    def overlap(u,s):
        return (torch.minimum(u+L[:,0:1]/s.clamp_min(1),ta+L/v.clamp_min(1))-
                torch.maximum(torch.maximum(u,ta),torch.zeros_like(ta))).clamp_min(0)
    phi=torch.stack(((c-a)/10,(overlap(c,vv)-overlap(a,ev))/10),-1)
    return gate.float(),torch.where(gate[...,None],phi,0.).clamp(-5,5)

def follow(x,front):
    e=x[:,0]
    vis=step(e,e[...,4:6],dt=1.,substeps=8)
    return ((vis[:,None,3]-e[:,None,3])/10).clamp(-2,2).expand_as(front)
