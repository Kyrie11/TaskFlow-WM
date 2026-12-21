"""Candidate-pair and temporal exposure probes. Exact current lane IDs only;
no learned role, route topology or counterfactual outcome labels. Public state only.
"""
import torch
from .features import dot,unit,perp,gather
from .physics import step
from .features_v11 import context


def shared_zone(x,valid,b,m):
    p=x[...,:2];t=m['t']; ep=p[:,0:1];et=t[:,0:1]
    z=b['conflicts']; d=z[:,None]-p[:,:,None];de=z[:,None]-ep[:,:,None]
    s=dot(d,t[:,:,None]);l=dot(d,perp(t)[:,:,None]);se=dot(de,et[:,:,None]);le=dot(de,perp(et)[:,:,None])
    base=b['conflict_mask'][:,None]&valid[...,None]&valid[:,0:1,None]
    lane=base&m['lane_ok'][...,None]&m['lane_ok'][:,0:1,None]&(m['lane_id']!=m['lane_id'][:,0:1])[...,None]
    if 'conflict_lane_ids' in b:
        pair=b['conflict_lane_ids'][:,None]; own=(pair==m['lane_id'][...,None,None]).any(-1);ego=(pair==m['lane_id'][:,0:1,None,None]).any(-1)
        own=base&own&m['lane_ok'][...,None];both=lane&own&ego
    else:
        # Unknown pair is not evidence of a shared conflict.
        own=torch.zeros_like(lane);both=own
    approach=both&(s>=-5)&(s<65)&(se>=-5)&(se<65)&(l.abs()<8)&(le.abs()<8)
    score=(s.abs()+se.abs()).masked_fill(~approach,1e6); idx=score.argmin(-1);ok=approach.any(-1)
    take=lambda q:q.gather(2,idx[...,None]).squeeze(-1)
    return gather(z,idx),ok,dict(any_candidate=base.any(-1),both_lanes=lane.any(-1),own_pair=own.any(-1),shared_pair=both.any(-1),approach=ok,selected_s=take(s),selected_ego_s=take(se.expand_as(s)))


def features(x,valid,b,mode,return_diag=False):
    res,m,old=context(x,valid,b,'v11_exposure',return_meta=True)
    base=context(x,valid,b,'v11_raw' if mode=='v12_hybrid_temporal' else 'v11_resource')
    p=x[...,:2];t=m['t'];n=perp(t);h=unit(x[...,2]);v=x[...,3];e=x[:,0];ep=p[:,0:1];eh=h[:,0:1];ev=v[:,0:1]
    zone,ok,diag=shared_zone(x,valid,b,m);front=m['front_mask']&(m['front_id']==b['ids'][:,0:1]);rear=m['rear_mask']&(m['rear_id']==b['ids'][:,0:1]);role=front|rear
    near=(p-ep).norm(dim=-1)<25;gate=(near|role|ok)&valid&valid[:,0:1]
    # All alternatives start from same public state. Fixed CV agent forecast.
    vis=step(e,e[...,4:6],dt=1.,substeps=10);ref=ep+eh*ev[...,None];dp=vis[:,None,:2]-ref
    et=t[:,0:1];s0=dot(zone-ref,et);s1=dot(zone-vis[:,None,:2],et);sa=dot(zone-(p+h*v[...,None]),t)
    # Signed time to zone, not silently removed when crossing during the forecast.
    # For stopped agents the time is censored; retain separate geometric role.
    timeok=ok&(ev>1)&(vis[:,None,3]>1)&(v>1)
    te0=(s0/ev.clamp_min(1)).clamp(-10,10);te1=(s1/vis[:,None,3].clamp_min(1)).clamp(-10,10);ta=(sa/v.clamp_min(1)).clamp(-10,10)
    dur=(b['size'][...,0]+4)/v.clamp_min(1);de0=(b['size'][:,0:1,0]+4)/ev.clamp_min(1);de1=(b['size'][:,0:1,0]+4)/vis[:,None,3].clamp_min(1)
    overlap=lambda a,d:(torch.minimum(a+d,ta+dur)-torch.maximum(torch.maximum(a,ta),torch.zeros_like(ta))).clamp_min(0)
    zz=lambda q:torch.where(timeok,q,0.)
    if mode=='v12_exposure_pair':
        exp=old.clone();exp[...,8]=zz((te1-te0)/10);exp[...,9]=zz((overlap(te1,de1)-overlap(te0,de0))/10);exp[...,13]=timeok.float();exp[...,14]=torch.where(ok,(s1-s0)/10,0.)
        # Preserve old generic gate for a controlled conflict-only ablation.
    else:
        # Temporal shape: displacement/velocity at .5 and 2s, plus gap at 1s,
        # signed ETA change, overlap integral and typed masks. No private A_t.
        q=e;delta=[];ov0=torch.zeros_like(v);ov1=torch.zeros_like(v)
        for j in range(1,21):
            q=step(q,e[...,4:6],dt=.1,substeps=2);tau=j*.1;pr=ep+eh*ev[...,None]*tau
            pa=p+h*v[...,None]*tau;d=q[:,None,:2]-pr;dv=unit(q[:,None,2])*q[:,None,3:4]-eh*ev[...,None]
            if j in (5,20):delta.extend([dot(d,t)/10,dot(d,n)/10,dot(dv,t)/10,dot(dv,n)/10])
            # Smooth occupancy surrogate on a common grid, not exact footprint collision.
            ai=(1-(zone-pa).norm(dim=-1)/(b['size'][...,0]/2+2).clamp_min(1)).clamp(0,1)
            er=(b['size'][:,0:1,0]/2+2).clamp_min(1)
            e0=(1-(zone-pr).norm(dim=-1)/er).clamp(0,1);e1=(1-(zone-q[:,None,:2]).norm(dim=-1)/er).clamp(0,1)
            ov0=ov0+.1*ai*e0;ov1=ov1+.1*ai*e1
        g=lambda q:torch.where(gate,q,0.)
        exp=torch.stack((*[g(d) for d in delta],dot(dp,t)*(front.float()-rear.float())/10,zz((te1-te0)/10),torch.where(ok,ov1-ov0,0.),front.float(),rear.float(),ok.float(),timeok.float(),gate.float()),-1)
    diag.update(time_valid=timeok,legacy_role=old[...,13]>0)
    if return_diag:return exp,diag
    return torch.cat((base[...,:32],exp),-1).clamp(-5,5)*valid[...,None]
