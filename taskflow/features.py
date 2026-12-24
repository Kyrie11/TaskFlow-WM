"""Geometric V1 proposal; no task labels, learned task core or feasibility."""
import torch
from .physics import step

from .modes import LEGACY_MODES, V11_MODES, V12_MODES, V13_MODES, V2A_MODES, V2B_MODES, V2C_MODES, MODES
DIM=48

def dot(x,y):return (x*y).sum(-1)
def unit(y):return torch.stack((y.cos(),y.sin()),-1)
def perp(x):return torch.stack((-x[...,1],x[...,0]),-1)
def gather(x,i):return torch.gather(x,1,i[...,None].expand(-1,-1,x.shape[-1]))
def scalar(x,i):return torch.gather(x,1,i)

def resource(x,valid,b):
    p=x[...,:2]; h=unit(x[...,2]); v=x[...,3]
    seg=b['lanes']; a=seg[...,:2]; d=seg[...,2:]-a
    length=d.norm(dim=-1).clamp_min(.01); tangent=d/length[...,None]
    diff=p[:,:,None,:]-a[:,None,:,:]
    s=(diff*tangent[:,None]).sum(-1).clamp_min(0)
    s=torch.minimum(s,length[:,None])
    off=diff-s[...,None]*tangent[:,None]
    dist=off.norm(dim=-1); align=(h[:,:,None]*tangent[:,None]).sum(-1)
    score=(dist+3*(1-align)).masked_fill(~b['lane_mask'][:,None],1e5)
    idx=score.argmin(-1); t=gather(tangent,idx); laneid=scalar(b['lane_ids'],idx)
    ld=score.gather(2,idx[...,None]).squeeze(-1)
    ok=b['lane_mask'].any(1)[:,None]&valid&(ld<12)
    t=torch.where(ok[...,None],t,h)
    laneid=torch.where(ok,laneid,-1)
    lateral=dot(off.gather(2,idx[...,None,None].expand(-1,-1,1,2)).squeeze(2),perp(t))
    lateral=torch.where(ok,lateral,0.)
    rel=p[:,None,:,:]-p[:,:,None,:]
    along=dot(rel,t[:,:,None]); lat=dot(rel,perp(t)[:,:,None])
    n=x.shape[1]; eye=torch.eye(n,device=x.device,dtype=torch.bool)[None]
    same=(laneid[:,:,None]==laneid[:,None,:]) & ok[:,:,None]&ok[:,None,:]
    pair=same&valid[:,None,:]&~eye&(lat.abs()<3.5)
    half=(b['size'][:,:,None,0]+b['size'][:,None,:,0])*.5
    gap=(along.abs()-half)
    def neighbor(front):
        mask=pair&(along>0 if front else along<0)
        g,j=gap.masked_fill(~mask,1e4).min(-1)
        exists=g<1e3; rv=scalar(v,j)-v
        return torch.where(exists,g.clamp(-10,80)/40,0),torch.where(exists,rv/15,0),exists,torch.where(exists,scalar(b['ids'],j),-1),j
    fg,fv,fm,fi,fj=neighbor(True);rg,rv,rm,ri,rj=neighbor(False)
    cd=b['conflicts'][:,None]-p[:,:,None]
    cs=dot(cd,t[:,:,None]); cl=dot(cd,perp(t)[:,:,None])
    cscr=cd.norm(dim=-1).masked_fill(~b['conflict_mask'][:,None]|(cs< -5),1e5)
    zi=cscr.argmin(-1); zd=cscr.gather(2,zi[...,None]).squeeze(-1)
    zm=(zd<65)&valid&b['conflict_mask'].any(1)[:,None]
    zone=gather(b['conflicts'],zi); zs=dot(zone-p,t); zl=dot(zone-p,perp(t))
    eta=zs.clamp_min(0)/v.clamp_min(1.)
    res=torch.stack((lateral/5,dot(t,h),dot(t,perp(h)),ok.float(),
                     fg,fv,fm.float(),rg,rv,rm.float(),
                     torch.where(zm,zs/50,0),torch.where(zm,zl/20,0),
                     torch.where(zm,eta.clamp_max(10)/10,0),zm.float(),
                     (v/30),((fg<.1)&fm).float()),-1)
    return res,dict(t=t,zone=zone,zone_mask=zm,lane_id=laneid,front_id=fi,rear_id=ri,lane_index=idx,lane_ok=ok,front_index=fj,rear_index=rj,front_mask=fm,rear_mask=rm)

def features(x,valid,b,mode,return_parts=False):
    p=x[...,:2]; h=unit(x[...,2]); v=x[...,3]
    e=x[:,0:1]; ep=e[...,:2]; eh=unit(e[...,2]); rel=ep-p
    raw=torch.stack((dot(rel,h)/50,dot(rel,perp(h))/20,
        dot(eh,h).expand_as(v),dot(eh,perp(h)).expand_as(v),
        (e[...,3]-v)/20,e[...,4].expand_as(v)/5,e[...,5].expand_as(v)/.22,
        x[...,4]/5,x[...,5]/.22,rel.norm(dim=-1)/50,
        dot(eh*e[...,3:4]-h*v[...,None],h)/20,
        dot(eh*e[...,3:4]-h*v[...,None],perp(h))/20,
        (rel.norm(dim=-1)<25).float(),valid[:,0:1].expand_as(v).float(),
        e[...,3].expand_as(v)/30,v/30),-1)
    glob=raw.clone()
    glob[...,0:4]=torch.cat((ep/50,eh),-1).expand(-1,x.shape[1],-1)
    # Remaining relative features are deliberately masked in global context slot.
    glob[...,4]=e[...,3]/30; glob[...,9:13]=0
    if mode in ("global","relative") and not return_parts:
        z=torch.zeros_like(raw)
        r=glob if mode=="global" else torch.cat((raw[...,:5],z[...,5:7],raw[...,7:]),-1)
        return torch.cat((r,z,z),-1).clamp(-5,5)*valid[...,None]
    res,meta=resource(x,valid,b)
    t=meta['t']; normal=perp(t)
    if mode=="map_raw":
        # Same candidate association, but scene-frame coordinates instead of
        # resource-relative progress/gaps/ETA. Same dimensionality.
        lane=gather(b['lanes'],meta['lane_index'])/50
        lm=meta['lane_ok']
        lane=torch.where(lm[...,None],lane,0)
        def nv(tag):
            j=meta[tag+'_index']; ok=meta[tag+'_mask']
            val=torch.cat((gather(p,j)/50,scalar(v,j)[...,None]/30),-1)
            return torch.cat((torch.where(ok[...,None],val,0),ok[...,None]),-1)
        zm=meta['zone_mask']
        zone=torch.where(zm[...,None],meta['zone']/50,0)
        geom=torch.cat((lane,lm[...,None],nv('front'),nv('rear'),zone,zm[...,None]),-1)
        r=torch.cat((raw[...,:5],torch.zeros_like(raw[...,5:7]),raw[...,7:]),-1)
        out=torch.cat((r,geom,torch.zeros_like(raw)),-1).clamp(-5,5)*valid[...,None]
        return (out,meta) if return_parts else out
    if mode in ("resource","raw") and not return_parts:
        z=torch.zeros_like(raw)
        r=raw if mode=="raw" else torch.cat((raw[...,:5],z[...,5:7],raw[...,7:]),-1)
        return torch.cat((r,res,z),-1).clamp(-5,5)*valid[...,None]
    # Visible ego state extrapolation, no newly selected control. Reference:
    # constant speed and heading from exactly the same boundary state.
    # Constant current a/k with projected integration over 1 second.
    ex=e[:,0]; active=step(ex,ex[...,4:6],dt=1.,substeps=4)
    ref=ep+eh*e[...,3:4]
    dp=active[:,None,:2]-ref
    dr=active[:,None,3]-e[...,3]
    actual=active[:,None,:2]-p; nominal=ref-p
    zone=meta['zone']; zm=meta['zone_mask']
    # Nominal one-second agent continuation; all ETA comparisons refer to
    # the same forecast boundary. Cross-zone association is geometric only.
    acv=p+h*v[...,None]
    dist0=(zone-ref).norm(dim=-1); dist1=(zone-active[:,None,:2]).norm(dim=-1)
    ez0=dist0/e[...,3].clamp_min(1); ez1=dist1/active[:,None,3].clamp_min(1)
    az=(zone-acv).norm(dim=-1)/v.clamp_min(1)
    ego_near_path=(dot(zone-ep,perp(eh)).abs()<8)&(dot(zone-ep,eh)>-5)
    zvalid=zm&ego_near_path
    eta_delta=(ez1-ez0).clamp(-10,10)
    # Approximate occupancy duration (length + 4 m zone extent)/speed.
    # Not a polygon/swept-footprint solver; only a V1 feature.
    dl=b['size'][...,0]+4
    ad=dl/v.clamp_min(1)
    ed0=dl[:,0:1]/e[...,3].clamp_min(1)
    ed1=dl[:,0:1]/active[:,None,3].clamp_min(1)
    ov0=(torch.minimum(ez0+ed0,az+ad)-torch.maximum(ez0,az)).clamp_min(0)
    ov1=(torch.minimum(ez1+ed1,az+ad)-torch.maximum(ez1,az)).clamp_min(0)
    ego_id=b['ids'][:,0:1]
    is_front=(meta['front_id']==ego_id)&meta['front_mask']
    is_rear=(meta['rear_id']==ego_id)&meta['rear_mask']
    gap_delta=dot(dp,t)*(is_front.float()-is_rear.float())
    exp=torch.stack((dot(dp,t)/10,dot(dp,normal)/10,dr.expand_as(v)/10,
         dot(actual,t)/50,dot(actual,normal)/20,
         gap_delta/10,is_front.float(),is_rear.float(),
         torch.where(zvalid,eta_delta/10,0),
         torch.where(zvalid,(ov1-ov0).clamp(-10,10)/10,0),
         dot(dp,h)/10,dot(dp,perp(h))/10,
         (actual.norm(dim=-1)-nominal.norm(dim=-1))/10,
         zvalid.float(),torch.where(zvalid,(dist1-dist0)/10,0),
         valid[:,0:1].expand_as(v).float()),-1)
    zero=torch.zeros_like(raw)
    # All variants have identical network dimensions. Context slots intentionally differ.
    slots={'global':(glob,zero,zero),'relative':(torch.cat((raw[...,:5],zero[...,5:7],raw[...,7:]),-1),zero,zero),
           'resource':(torch.cat((raw[...,:5],zero[...,5:7],raw[...,7:]),-1),res,zero),'raw':(raw,res,zero),
           'exposure':(torch.cat((raw[...,:5],zero[...,5:7],raw[...,7:]),-1),res,exp),
           'hybrid':(raw,res,exp)}
    out=torch.cat(slots[mode],-1).clamp(-5,5)*valid[...,None]
    return (out,meta) if return_parts else out

legacy_features=features

def features(x,valid,b,mode,return_parts=False):
    if mode.startswith('v11_'):
        from .features_v11 import context
        if return_parts:raise ValueError('Use features_v11.context(return_meta=True)')
        return context(x,valid,b,mode)
    if mode.startswith('v12_'):
        from .exposure_v12 import features as exposure_features
        return exposure_features(x,valid,b,mode)
    if mode.startswith('v14_') and mode.removeprefix('v14_') in ('local','broadcast','front','reverse','permuted','surface_off','linear','quadratic','shared','context','front_linear','front_lag3','front_mix'):
        from .v14 import local_features
        return local_features(x,valid,b,mode.removeprefix('v14_'))
    if mode=='v13_velocity_init' or mode.startswith(('v14_','v2d_')):
        from .features_v11 import context
        return context(x,valid,b,'v11_resource')
    if mode.startswith('v13_'):
        from .exposure_v13 import features as feature_probe
        return feature_probe(x,valid,b,mode)
    if mode.startswith(('v2a_','v2b_','v2c_')):
        from .features_v11 import context
        return context(x,valid,b,'v11_resource')
    return legacy_features(x,valid,b,mode,return_parts)
