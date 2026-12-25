"""V1.1 geometry. History-only state, typed masks, delta-only exposure.
Lane IDs are persistent map identities, not inferred driver intentions.
"""
import torch
from .features import dot,unit,perp,gather,scalar
from .physics import step,wrap


def geometry(x,valid,b,bound_lane=None,bound_front=None):
    p=x[...,:2]; h=unit(x[...,2]); v=x[...,3]
    seg=b['lanes']; a=seg[...,:2]; d=seg[...,2:]-a
    length=d.norm(dim=-1).clamp_min(.01); tangent=d/length[...,None]
    diff=p[:,:,None,:]-a[:,None]; s=(diff*tangent[:,None]).sum(-1)
    s=torch.minimum(s.clamp_min(0),length[:,None]); off=diff-s[...,None]*tangent[:,None]
    dist=off.norm(dim=-1); align=dot(h[:,:,None],tangent[:,None])
    allowed=b['lane_mask'][:,None]& (align>.5)
    if bound_lane is not None:allowed=allowed&(b['lane_ids'][:,None]==bound_lane[...,None])&(bound_lane[...,None]>=0)
    idx=(dist+2*(1-align)).masked_fill(~allowed,1e5).argmin(-1)
    take=lambda y:y.gather(2,idx[...,None]).squeeze(-1)
    ok=valid&take(allowed)&(take(dist)<(8 if bound_lane is not None else 5))
    t=torch.where(ok[...,None],gather(tangent,idx),h)
    lid=torch.where(ok,scalar(b['lane_ids'],idx),-1)
    lat=dot(off.gather(2,idx[...,None,None].expand(-1,-1,1,2)).squeeze(2),perp(t))
    lat=torch.where(ok,lat,0.)
    # Lane arc position (on same directed lane) where present; chord fallback on old shards.
    arc=take(s)
    if 'lane_s' in b:arc=arc+scalar(b['lane_s'],idx)
    rel=p[:,None]-p[:,:,None]; along=dot(rel,t[:,:,None]); lateral=dot(rel,perp(t)[:,:,None])
    if 'lane_s' in b:along=torch.where((lid[:,:,None]==lid[:,None,:])&ok[:,:,None]&ok[:,None,:],arc[:,None,:]-arc[:,:,None],along)
    eye=torch.eye(p.shape[1],device=x.device,dtype=torch.bool)[None]
    same=(lid[:,:,None]==lid[:,None,:])&ok[:,:,None]&ok[:,None,:]
    pair=same&valid[:,None,:]&~eye&(lateral.abs()<5)&(dot(h[:,:,None],h[:,None,:])>.5)
    gap=along.abs()-(b['size'][:,:,None,0]+b['size'][:,None,:,0])*.5
    def neighbor(front):
        m=pair&(along>0 if front else along<0)
        if front and bound_front is not None:m=m&(b['ids'][:,None,:]==bound_front[...,None])&(bound_front[...,None]>=0)
        g,j=gap.masked_fill(~m,1e4).min(-1); exists=g<1e3
        return torch.where(exists,g,0.),torch.where(exists,scalar(v,j)-v,0.),exists,j,torch.where(exists,scalar(b['ids'],j),-1)
    fg,fv,fm,fj,fi=neighbor(True);rg,rv,rm,rj,ri=neighbor(False)
    cd=b['conflicts'][:,None]-p[:,:,None]; cs=dot(cd,t[:,:,None]); cl=dot(cd,perp(t)[:,:,None])
    # A path-pair annotation is stronger than Euclidean proximity. Old shards
    # fallback to a narrow forward corridor and are labelled approximate.
    zm0=b['conflict_mask'][:,None] & (cs>=-5)&(cs<65)&(cl.abs()<8)&ok[...,None]
    if 'conflict_lane_ids' in b:zm0=zm0&(b['conflict_lane_ids'][:,None]==lid[...,None,None]).any(-1)
    zi=(cd.norm(dim=-1)).masked_fill(~zm0,1e5).argmin(-1)
    zm=valid&zm0.gather(2,zi[...,None]).squeeze(-1)
    zone=gather(b['conflicts'],zi); zs=dot(zone-p,t); zl=dot(zone-p,perp(t)); eta=zs.clamp_min(0)/v.clamp_min(1)
    z=lambda q:torch.where(zm,q,0.)
    res=torch.stack((lat/5,dot(t,h),dot(t,perp(h)),ok.float(),fg.clamp(-10,80)/40,fv/15,fm.float(),rg.clamp(-10,80)/40,rv/15,rm.float(),z(zs/50),z(zl/20),z(eta.clamp_max(10)/10),zm.float(),v/30,((fg<4)&fm).float()),-1)
    meta=dict(t=t,lane_id=lid,lane_ok=ok,lane_index=idx,lateral=lat,front_id=fi,front_index=fj,front_mask=fm,front_gap=fg,front_dv=fv,rear_id=ri,rear_index=rj,rear_mask=rm,zone=zone,zone_mask=zm,zone_index=zi,arc=arc)
    return res,meta


def context(x,valid,b,mode,history=None,anchor=None,return_meta=False,cache15=None):
    mode=mode.removeprefix('v11_'); p=x[...,:2]; h=unit(x[...,2]); v=x[...,3]
    e=x[:,0:1]; ep=e[...,:2]; eh=unit(e[...,2]); rel=ep-p
    raw=torch.stack((dot(rel,h)/50,dot(rel,perp(h))/20,dot(eh,h),dot(eh,perp(h)),(e[...,3]-v)/20,
                     e[...,4].expand_as(v)/5,e[...,5].expand_as(v)/.22,x[...,4]/5,x[...,5]/.22,rel.norm(dim=-1)/50,
                     dot(eh*e[...,3:4]-h*v[...,None],h)/20,dot(eh*e[...,3:4]-h*v[...,None],perp(h))/20,
                     (rel.norm(dim=-1)<25).float(),valid[:,0:1].expand_as(v).float(),e[...,3].expand_as(v)/30,v/30),-1)
    zero=torch.zeros_like(raw); relraw=torch.cat((raw[...,:5],zero[...,5:7],raw[...,7:]),-1)
    if mode in ('global','relative') and not return_meta:
        g=relraw.clone()
        if mode=='global':
            g[...,0:4]=torch.cat((ep/50,eh),-1).expand(-1,x.shape[1],-1);g[...,4]=e[...,3]/30;g[...,9:13]=0
        return torch.cat((g,zero,zero),-1).clamp(-5,5)*valid[...,None]
    res,m=geometry(x,valid,b) if cache15 is None else cache15
    if mode=='map_raw':
        lane=torch.where(m['lane_ok'][...,None],gather(b['lanes'],m['lane_index'])/50,0.)
        def neighbor(tag):
            ok=m[tag+'_mask'];j=m[tag+'_index'];q=torch.cat((gather(p,j)/50,scalar(v,j)[...,None]/30),-1)
            return torch.cat((torch.where(ok[...,None],q,0.),ok[...,None]),-1)
        z=m['zone_mask'];geom=torch.cat((lane,m['lane_ok'][...,None],neighbor('front'),neighbor('rear'),torch.where(z[...,None],m['zone']/50,0.),z[...,None]),-1)
        return torch.cat((relraw,geom,zero),-1).clamp(-5,5)*valid[...,None]
    if mode in ('resource','raw') and not return_meta:
        return torch.cat((raw if mode=='raw' else relraw,res,zero),-1).clamp(-5,5)*valid[...,None]
    t=m['t']; normal=perp(t); ex=e[:,0]; vis=step(ex,ex[...,4:6],dt=1.,substeps=8); ref=ep+eh*e[...,3:4]
    dp=vis[:,None,:2]-ref; dv=vis[:,None,3]-e[...,3]; dvel=unit(vis[:,None,2])*vis[:,None,3:4]-eh*e[...,3:4]
    egoid=b['ids'][:,0:1]; front=(m['front_id']==egoid)&m['front_mask']; rear=(m['rear_id']==egoid)&m['rear_mask']
    zone=m['zone']; e_lid=m['lane_id'][:,0:1]; e_t=m['t'][:,0:1]
    zvalid=m['zone_mask']&m['lane_ok'][:,0:1]&(dot(zone-ep,e_t)>-5)&(dot(zone-ep,perp(e_t)).abs()<8)
    if 'conflict_lane_ids' in b:
        pair=b['conflict_lane_ids'].gather(1,m['zone_index'][...,None].expand(-1,-1,2))
        zvalid=zvalid&(pair==e_lid[...,None]).any(-1)&(e_lid!=m['lane_id'])
    else:zvalid=zvalid&(e_lid!=m['lane_id'])
    # Signed approach distance avoids reporting approaching ETA after passing a zone.
    acv=p+h*v[...,None]; ds0=dot(zone-ref,e_t);ds1=dot(zone-vis[:,None,:2],e_t); da=dot(zone-acv,t)
    zvalid=zvalid&(ds0>=0)&(ds1>=0)&(da>=0)&(e[...,3]>1)&(vis[:,None,3]>1)&(v>1)
    ez0=ds0/e[...,3].clamp_min(1);ez1=ds1/vis[:,None,3].clamp_min(1);az=da/v.clamp_min(1)
    dur=(b['size'][...,0]+4)/v.clamp_min(1);ed0=(b['size'][:,0:1,0]+4)/e[...,3].clamp_min(1);ed1=(b['size'][:,0:1,0]+4)/vis[:,None,3].clamp_min(1)
    overlap=lambda a,d:(torch.minimum(a+d,az+dur)-torch.maximum(a,az)).clamp_min(0)
    role=front|rear|zvalid; near=(rel.norm(dim=-1)<25)&valid
    # Pure differences, not absolute duplicate geometry. Explicit masks; generic near-context residual separate.
    gate=(role|near)&valid
    g=lambda q:torch.where(gate,q,0.)
    zz=lambda q:torch.where(zvalid,q,0.)
    exp=torch.stack((g(dot(dp,t)/10),g(dot(dp,normal)/10),g(dv.expand_as(v)/10),g(dot(dvel,t)/10),g(dot(dvel,normal)/10),
        dot(dp,t)*(front.float()-rear.float())/10,front.float(),rear.float(),zz((ez1-ez0).clamp(-10,10)/10),zz((overlap(ez1,ed1)-overlap(ez0,ed0)).clamp(-10,10)/10),
        g(dot(dp,h)/10),g(dot(dp,perp(h))/10),g(((vis[:,None,:2]-p).norm(dim=-1)-(ref-p).norm(dim=-1))/10),zvalid.float(),zz((ds1-ds0)/10),gate.float()),-1)
    if return_meta:return res,m,exp
    return torch.cat((raw if mode=='hybrid' else relraw,res,exp),-1).clamp(-5,5)*valid[...,None]
