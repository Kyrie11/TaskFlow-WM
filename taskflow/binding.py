"""V2a restricted geometric task/controller pilot, NOT full Task Posterior/ELBO.
Binding persists on the sampled rollout; no private future observations enter it.
"""
import torch
from .features_v11 import geometry
from .features import dot,unit,perp
from .physics import bounds,project,wrap

def birth(x,valid,b,cache15=None):
    _,m=geometry(x,valid,b) if cache15 is None else cache15
    return dict(lane=m['lane_id'],front=m['front_id'],speed=x[...,3].clamp(0,35),
                lateral=m['lateral'].clamp(-1.5,1.5),gap=m['front_gap'].clamp(3,35))

def anchored(x,valid,b,a,cache15=None):
    _,m=geometry(x,valid,b,bound_lane=a['lane'],bound_front=a['front']) if cache15 is None else cache15
    ok=m['lane_ok']&(a['lane']>=0); fm=m['front_mask']&(a['front']>=0)
    # The lane/leader identity and birth envelope stay fixed; target geometry moves.
    # At unresolved/missing binding, do not falsely score goal satisfaction.
    v=x[...,3]; errlat=m['lateral']-a['lateral']; errv=a['speed']-v
    yawerr=wrap(torch.atan2(m['t'][...,1],m['t'][...,0])-x[...,2]); gaperr=m['front_gap']-a['gap']
    ga=torch.where(fm,.22*gaperr+.65*m['front_dv'],torch.full_like(v,1e3))
    ac=torch.minimum(.6*errv,ga).clamp(-6,4)
    k=(1.2*yawerr/(v.clamp_min(3))-.12*errlat/(v.clamp_min(3))).clamp(-.15,.15)
    nom=torch.stack((ac,k),-1);nom=torch.where(ok[...,None],nom,x[...,4:6])
    nom=project(x,nom)
    lo,hi=bounds(x); width=x.new_tensor([.6,.015]); blo=torch.maximum(lo,nom-width);bhi=torch.minimum(hi,nom+width)
    # Null/temporarily absent binding uses unrestricted direct control, but keeps identity.
    blo=torch.where(ok[...,None],blo,lo);bhi=torch.where(ok[...,None],bhi,hi)
    feat=torch.stack((ok.float(),fm.float(),a['speed']/30,a['lateral']/5,a['gap']/40,
        errv/10,torch.where(ok,errlat/5,0.),torch.where(ok,yawerr,0.),torch.where(fm,gaperr/40,0.),
        torch.where(fm,m['front_dv']/15,0.),nom[...,0]/5,nom[...,1]/.22,(a['lane']>=0).float(),(a['front']>=0).float(),
        torch.where(ok,(errlat.abs()-.75).clamp_min(0)/5,0.),torch.where(fm,(-gaperr-2).clamp_min(0)/40,0.)), -1)
    return feat,blo,bhi,dict(lane=a['lane'],front=a['front'],resolved=ok,front_resolved=fm,nominal=nom,lat_error=errlat.abs(),speed_error=errv.abs())


def refresh_values(x,valid,b,a):
    _,m=geometry(x,valid,b,bound_lane=a['lane'],bound_front=a['front'])
    return dict(a,speed=x[...,3].clamp(0,35),lateral=torch.where(m['lane_ok'],m['lateral'].clamp(-1.5,1.5),a['lateral']),gap=torch.where(m['front_mask'],m['front_gap'].clamp(3,35),a['gap']))
