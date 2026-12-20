"""Measurement/coverage audit: no model training and no future in resource association."""
import argparse,collections
import numpy as np
import torch
from .common import setup,loader,move,dump,manifest_hash
from .physics import inverse_target,step,wrap
from .features import resource,unit
from .features_v11 import geometry,context

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=16);p.add_argument('--workers',type=int,default=2);p.add_argument('--max-batches',type=int,default=0);p.add_argument('--seed',type=int,default=17);p.add_argument('--horizon',type=int,default=20);a=p.parse_args();assert 1<=a.horizon<=80
    dev=setup(a.seed,a.device);results={}
    def summary(v):
        if not v:return None
        z=np.concatenate(v);return dict(n=len(z),mean=float(z.mean()),p50=float(np.quantile(z,.5)),p95=float(np.quantile(z,.95)),p99=float(np.quantile(z,.99)))
    with torch.no_grad():
        for split in ('train','val','test_id','test_ood'):
            try:dl=loader(a.data,split,a.batch_size,a.workers)
            except ValueError:continue
            c=collections.Counter();d=collections.defaultdict(list)
            def add(k,x,m):
                if m.any():d[k].append(x[m].cpu().numpy().reshape(-1))
            for j,b in enumerate(dl):
                if a.max_batches and j>=a.max_batches:break
                b=move(b,dev);x=b['x'][:,10];y=b['x'][:,11];valid=b['valid'][:,10];active=valid.clone();active[:,0]=False;mask=active&b['valid'][:,11]
                _,old=resource(x,valid,b);_,new,exp=context(x,valid,b,'v11_exposure',return_meta=True)
                c.update(scenes=len(x),agents=int(active.sum()),old_null=int((active&~old['lane_ok']).sum()),new_null=int((active&~new['lane_ok']).sum()),old_conflict=int((active&old['zone_mask']).sum()),new_conflict=int((active&new['zone_mask']).sum()),new_front=int((active&new['front_mask']).sum()),ego_gap_role=int((active&((exp[...,6]>0)|(exp[...,7]>0))).sum()),ego_conflict_role=int((active&(exp[...,13]>0)).sum()),map_cap=int(b['lane_mask'].all(1).sum()),agent_cap=int(valid.all(1).sum()))
                if 'map_total_segments' in b:add('map_total_segments',b['map_total_segments'].float(),torch.ones(len(x),device=dev,dtype=torch.bool))
                _,u,clip,km=inverse_target(x,y);pred=step(x,u); delta=y[...,:2]-x[...,:2]; fd=delta.norm(dim=-1)/.1; raw_speed=.5*(x[...,3]+y[...,3]);speederr=(fd-raw_speed).abs(); poseerr=(pred[...,:2]-y[...,:2]).norm(dim=-1)
                c.update(proxy=int(mask.sum()),curvature_valid=int((mask&km).sum()),accel_clip_gt025=int((mask&(clip[...,0]>.25)).sum()),curvature_clip_gt005=int((mask&km&(clip[...,1]>.005)).sum()),speed_pose_mismatch_gt1=int((mask&(speederr>1)).sum()))
                for name,m in [('all',mask),('slow',mask&(x[...,3]<1)),('moving',mask&(x[...,3]>=1)),('ego',valid&b['valid'][:,11]&~active)]:
                    add('accel_projection_'+name,clip[...,0],m);add('curvature_projection_'+name,clip[...,1],m&km);add('speed_pose_mismatch_'+name,speederr,m);add('one_tick_position_error_'+name,poseerr,m);add('one_tick_velocity_error_'+name,(pred[...,3]-y[...,3]).abs(),m);add('one_tick_heading_error_'+name,wrap(pred[...,2]-y[...,2]).abs(),m)
                # CV baseline and observed map coverage on identical observed ticks.
                gt=b['x'][:,11:11+a.horizon];obs=b['valid'][:,11:11+a.horizon]&active[:,None]
                ts=torch.arange(1,a.horizon+1,device=dev)*.1;cv=x[:,None,:,:2]+ts[None,:,None,None]*x[:,None,:,3:4]*unit(x[:,None,:,2]);er=(cv-gt[...,:2]).norm(dim=-1)
                count=obs.sum((1,2));add('cv_scene_ade',(er*obs).sum((1,2))/count.clamp_min(1),count>0);count=obs[:,-1].sum(1);add('cv_scene_fde',(er[:,-1]*obs[:,-1]).sum(1)/count.clamp_min(1),count>0)
                # Geometry coverage at target states (diagnostic only; not passed to network).
                for t in (0,a.horizon-1):
                    g=gt[:,t];m=obs[:,t];_,meta=geometry(g,b['valid'][:,11+t]&valid,b);c['logged_future_ticks_checked']+=int(m.sum());c['logged_future_null']+=int((m&~meta['lane_ok']).sum())
            n=max(c['agents'],1);results[split]=dict(counts=dict(c),fractions={k:c[k]/n for k in ['old_null','new_null','old_conflict','new_conflict','new_front','ego_gap_role','ego_conflict_role']},metrics={k:summary(v) for k,v in d.items()})
    dump(a.out,dict(config=vars(a),manifest_sha256=manifest_hash(a.data),splits=results));print(a.out)
if __name__=='__main__':main()
