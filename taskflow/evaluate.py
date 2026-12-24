"""Factual ego-action replay. Metrics are research proxies, not official WOSAC."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from .common import setup,loader,move,load_model,manifest_hash,dump
from .model import rollout
from .physics import step,wrap,AMIN,AMAX,KMAX,JMAX,KRATE

def avg(x,m,dims):
    return (x*m).sum(dims)/m.sum(dims).clamp_min(1)

def sat_collision(x,valid,size):
    # OBB overlap; exact rectangle axes, ignoring height.
    p=x[...,:2]; yaw=x[...,2];h=torch.stack((yaw.cos(),yaw.sin()),-1)
    n=torch.stack((-h[...,1],h[...,0]),-1)
    d=p[:,:,:,None]-p[:,:,None,:]; h1=h[:,:,:,None];h2=h[:,:,None,:];n1=n[:,:,:,None];n2=n[:,:,None,:]
    l1=size[:,None,:,None,0]/2;l2=size[:,None,None,:,0]/2
    w1=size[:,None,:,None,1]/2;w2=size[:,None,None,:,1]/2
    dot=lambda a,b:(a*b).sum(-1).abs()
    hit=torch.ones_like(d[...,0],dtype=torch.bool)
    for ax in (h1,n1,h2,n2):
        hit &= dot(d,ax)<(l1*dot(h1,ax)+w1*dot(n1,ax)+l2*dot(h2,ax)+w2*dot(n2,ax))
    mask=valid[:,:,None,:]&valid[:,:,:,None]
    eye=torch.eye(p.shape[2],dtype=torch.bool,device=p.device)
    return (hit&mask&~eye).any((-1,-2))

def summarize(rows,out,meta):
    keys=[k for k in rows[0] if k not in ('sid','layout','near_ego')]
    groups={'all':rows}
    for key in ('corridor','junction'):groups[key]=[r for r in rows if r['layout']==key]
    groups['near_ego']=[r for r in rows if r['near_ego']]
    result={}
    rng=np.random.default_rng(17)
    for name,group in groups.items():
        if not group:continue
        d={'scenes':len(group)}
        for k in keys:
            clusters={}
            for r in group:
                if r[k] is not None:clusters.setdefault(r['sid'].split(':')[0],[]).append(r[k])
            vals=np.asarray([np.mean(v) for v in clusters.values()],float)
            if len(vals):
                # Chunked bootstrap to keep memory bounded.
                boot=np.array([rng.choice(vals,len(vals),replace=True).mean() for _ in range(200)])
                d[k]={'mean':float(vals.mean()),'ci95':[float(x) for x in np.percentile(boot,[2.5,97.5])],'n':len(vals)}
        result[name]=d
    dump(Path(out)/'metrics.json',dict(meta,groups=result))
    with (Path(out)/'scenes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--ckpt',required=True)
    p.add_argument('--out',required=True);p.add_argument('--split',default='test_id')
    p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--horizon',type=int,default=20);p.add_argument('--samples',type=int,default=4);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--max-scenes',type=int,default=0);p.add_argument('--logged-ego',action='store_true')
    p.add_argument('--batch-samples',action='store_true')
    a=p.parse_args();assert 1<=a.horizon<=80 and a.samples>=2
    device=setup(a.seed,a.device);m,c=load_model(a.ckpt,device)
    digest=manifest_hash(a.data)
    if digest!=c['manifest_sha256']:raise ValueError('Checkpoint and factual evaluation dataset manifests differ')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[];lat=[];h=a.horizon
    rng=torch.Generator(device=device).manual_seed(a.seed)
    with torch.no_grad():
        for b in loader(a.data,a.split,a.batch_size,a.workers):
            b=move(b,device);B,T,N,D=b['x'].shape
            y=b['x'][:,11:11+h]; active=b['valid'][:,10];obs=b['valid'][:,11:11+h]&active[:,None]
            mask=obs.clone();mask[:,:,0]=False
            if device.type=='cuda':torch.cuda.synchronize()
            t=time.perf_counter()
            rr=rollout(m,b,10,h,replay_ego=a.logged_ego);mean=rr['x']
            if device.type=='cuda':torch.cuda.synchronize()
            lat.append(1000*(time.perf_counter()-t)/B)
            if a.batch_samples:
                from .fast_eval import sample_batch
                nz=torch.stack([torch.randn((B,h,N,2),device=device,generator=rng) for _ in range(a.samples)])
                samples=sample_batch(m,b,h,nz,a.logged_ego)
            else:
                samples=torch.stack([rollout(m,b,10,h,noise=torch.randn((B,h,N,2),device=device,generator=rng),replay_ego=a.logged_ego)['x'] for _ in range(a.samples)])
            err=(mean[...,:2]-y[...,:2]).norm(dim=-1)
            ade=avg(err,mask,(1,2));fde=avg(err[:,-1],mask[:,-1],1)
            es1=(samples[...,:2]-y[None,...,:2]).norm(dim=-1).mean(0)
            es2=torch.zeros_like(es1)
            for i in range(a.samples):
                for j in range(i+1,a.samples):es2+=(samples[i,...,:2]-samples[j,...,:2]).norm(dim=-1)
            energy=avg(es1-es2/(a.samples*(a.samples-1)),mask,(1,2))
            joint=torch.stack([avg((s[...,:2]-y[...,:2]).norm(dim=-1),mask,(1,2)) for s in samples]).min(0).values
            collision=sat_collision(mean,active[:,None].expand(-1,h,-1),b['size']).float().mean(1)
            goldcol=sat_collision(y,obs,b['size']).float().mean(1)
            matched_collision=sat_collision(mean,obs,b['size']).float().mean(1)
            # Compare map proxy on the same logged validity mask, not an absolute safety metric.
            gp=y[...,:2];gl=b['lanes'];gq=gl[...,:2];gd=gl[...,2:]-gq
            gr=gp[:,:,:,None]-gq[:,None,None];ga=((gr*gd[:,None,None]).sum(-1)/gd.square().sum(-1).clamp_min(.01)[:,None,None]).clamp(0,1)
            gdist=(gr-ga[...,None]*gd[:,None,None]).norm(dim=-1).masked_fill(~b['lane_mask'][:,None,None],1e4).min(-1).values
            goldoff=avg((gdist>4).float(),mask,(1,2))
            tgrid=torch.arange(1,h+1,device=device)*.1; init=b['x'][:,10]; hh=torch.stack((init[...,2].cos(),init[...,2].sin()),-1)
            cv=init[:,None,:,:2]+tgrid[None,:,None,None]*init[:,None,:,3:4]*hh[:,None]
            cvade=avg((cv-y[...,:2]).norm(dim=-1),mask,(1,2))
            if rr['binding']:
                resolved=torch.stack([q['resolved'] for q in rr['binding']],1);ids=torch.stack([q['lane'] for q in rr['binding']],1);frontids=torch.stack([q['front'] for q in rr['binding']],1)
                laterr=torch.stack([q['lat_error'] for q in rr['binding']],1);nom=torch.stack([q['nominal'] for q in rr['binding']],1)
                delta_control=(rr['u']-nom).abs()
            # nearest lane centerline proxy; map coverage is not drivable-area containment.
            p=mean[...,:2];lan=b['lanes'];q=lan[...,:2];d=lan[...,2:]-q
            r=p[:,:,:,None]-q[:,None,None]; alpha=((r*d[:,None,None]).sum(-1)/d.square().sum(-1).clamp_min(.01)[:,None,None]).clamp(0,1)
            dist=(r-alpha[...,None]*d[:,None,None]).norm(dim=-1).masked_fill(~b['lane_mask'][:,None,None],1e4).min(-1).values
            off=avg((dist>4).float(),mask,(1,2));egoerr=(mean[:,:,0,:2]-y[:,:,0,:2]).norm(dim=-1).mean(1)
            vdiff=(mean[...,3]-y[...,3]).abs()
            heading=wrap(mean[...,2]-y[...,2]).abs()
            prev=rr['pre']
            jerk=(mean[...,4]-prev[...,4]).abs()/.1
            krate=(mean[...,5]-prev[...,5]).abs()/.1
            lateral_acc=(mean[...,3].square()*mean[...,5]).abs()
            _,physical_diag=step(prev,rr['u'],return_diagnostics=True);peak_lat=physical_diag['peak_lateral_acc']
            violation=(mean[...,3]<-1e-5)|(mean[...,4]<AMIN-1e-4)|(mean[...,4]>AMAX+1e-4)|(mean[...,5].abs()>KMAX+1e-4)|(jerk>JMAX+1e-3)|(krate>KRATE+1e-3)
            near=((b['x'][:,10,:,:2]-b['x'][:,10,0:1,:2]).norm(dim=-1)<25)
            predmask=active[:,None].expand(-1,h,-1).clone();predmask[:,:,0]=False
            # Fixed pre-action actor-heading frame, not a road tangent when
            # the car is misaligned. Use identical raw groups across variants.
            normal=torch.stack((-hh[...,1],hh[...,0]),-1)
            xy=mean[...,:2]-y[...,:2]
            long_err=(xy*hh[:,None]).sum(-1).abs()
            lat_err=(xy*normal[:,None]).sum(-1).abs()
            if rr['binding']:
                front_all=torch.stack([q['front_resolved'] for q in rr['binding']],1)
            has_lane=b['lane_mask'].any(1)
            nearby=(near[:,1:] & active[:,1:]).any(1)
            if a.batch_samples:
                # Stage compact summary tensors on the host. Avoid per-car
                # boolean indexing and dozens of scalar synchronizations on CUDA.
                ade,fde,joint,energy,collision,goldcol,matched_collision,cvade,goldoff,off,egoerr=(
                    torch.stack((ade,fde,joint,energy,collision,goldcol,matched_collision,cvade,goldoff,off,egoerr)).cpu())
                err,vdiff,heading,jerk,lateral_acc,peak_lat,long_err,lat_err=(
                    torch.stack((err,vdiff,heading,jerk,lateral_acc,peak_lat,long_err,lat_err)).cpu())
                mask,predmask,violation=torch.stack((mask,predmask,violation)).cpu()
                near,init,has_lane,nearby=near.cpu(),init.cpu(),has_lane.cpu(),nearby.cpu()
                if rr['binding']:
                    resolved,front_all=torch.stack((resolved,front_all)).cpu()
                    ids,frontids=torch.stack((ids,frontids)).cpu()
                    laterr,delta_control=laterr.cpu(),delta_control.cpu()
            for i in range(B):
                if not mask[i].any():continue
                row=dict(sid=b['sid'][i],layout=b['layout'][i],near_ego=bool(nearby[i]),
                    ade_m=float(ade[i]),fde_m=float(fde[i]) if mask[i,-1].any() else None,
                    min_joint_ade_m=float(joint[i]),energy_m=float(energy[i]),collision_tick_fraction=float(collision[i]),
                    logged_collision_tick_fraction=float(goldcol[i]),matched_collision_tick_fraction=float(matched_collision[i]),cv_ade_m=float(cvade[i]),logged_lane_dist_gt4_fraction=float(goldoff[i]) if has_lane[i] else None,lane_dist_gt4_fraction=float(off[i]) if has_lane[i] else None,
                    ego_replay_ade_m=float(egoerr[i]),valid_agent_ticks=int(mask[i].sum()),
                    heading_mae_rad=float(heading[i][mask[i]].mean()),jerk_abs_mean=float(jerk[i][predmask[i]].mean()),
                    lateral_acc_abs_mean=float(lateral_acc[i][predmask[i]].mean()),
                    lateral_acc_gt3_fraction=float((lateral_acc[i][predmask[i]]>3).float().mean()),lateral_acc_gt5_fraction=float((lateral_acc[i][predmask[i]]>5).float().mean()),
                    substep_lateral_acc_gt3_fraction=float((peak_lat[i][predmask[i]]>3).float().mean()),substep_lateral_acc_gt5_fraction=float((peak_lat[i][predmask[i]]>5).float().mean()),
                    envelope_violation_fraction=float(violation[i][predmask[i]].float().mean()))
                row.update(actor_frame_long_mae_m=float(long_err[i][mask[i]].mean()),
                           actor_frame_lat_mae_m=float(lat_err[i][mask[i]].mean()))
                for label,group in [('moving',init[i,:,3]>=1),('slow',init[i,:,3]<1)]:
                    gm=mask[i]&group[None]
                    row[label+'_ade_m']=float(err[i][gm].mean()) if gm.any() else None
                    row[label+'_velocity_mae']=float(vdiff[i][gm].mean()) if gm.any() else None
                    row[label+'_valid_ticks']=int(gm.sum())
                for label,cond in [('moving',init[i,:,3]>=1),('slow',init[i,:,3]<1)]:
                    jm=predmask[i]&cond[None]
                    row[label+'_jerk']=float(jerk[i][jm].mean()) if jm.any() else None
                    row[label+'_jerk_gt8']=float((jerk[i][jm]>8).float().mean()) if jm.any() else None
                if rr['binding']:
                    bm=predmask[i]; rm=bm&resolved[i]; front_res=front_all[i]; born=(ids[i,0]>=0)[None].expand_as(bm)&bm
                    row.update(binding_initial_eligible_fraction=float(born.sum()/bm.sum()),binding_resolved_given_initial=float(resolved[i][born].float().mean()) if born.any() else None,front_resolved_given_bound=float(front_res[bm&(frontids[i]>=0)].float().mean()) if (bm&(frontids[i]>=0)).any() else None,nominal_accel_residual_gt90_fraction=float((delta_control[i,...,0][rm]>.54).float().mean()) if rm.any() else None,nominal_curvature_residual_gt90_fraction=float((delta_control[i,...,1][rm]>.0135).float().mean()) if rm.any() else None)
                    row.update(binding_resolved_fraction=float(resolved[i][bm].float().mean()),binding_null_fraction=float((ids[i][bm]<0).float().mean()),binding_change_fraction=float(((ids[i]!=ids[i,0])&bm).sum()/bm.sum()),front_binding_change_fraction=float(((frontids[i]!=frontids[i,0])&bm).sum()/bm.sum()),binding_lateral_error_m=float(laterr[i][rm].mean()) if rm.any() else None,nominal_accel_residual_mean=float(delta_control[i,...,0][rm].mean()) if rm.any() else None,nominal_curvature_residual_mean=float(delta_control[i,...,1][rm].mean()) if rm.any() else None)
                for t_idx in (5,10,20,40,80):
                    if t_idx<=h:
                        mm=mask[i,t_idx-1]
                        row[f'velocity_mae_{t_idx/10:g}s']=float(vdiff[i,t_idx-1][mm].mean()) if mm.any() else None
                        row[f'position_mae_{t_idx/10:g}s']=float(err[i,t_idx-1][mm].mean()) if mm.any() else None
                        nm=mm&near[i]
                        row[f'near_velocity_mae_{t_idx/10:g}s']=float(vdiff[i,t_idx-1][nm].mean()) if nm.any() else None
                rows.append(row)
                if a.max_scenes and len(rows)>=a.max_scenes:break
            if a.max_scenes and len(rows)>=a.max_scenes:break
    if not rows:raise RuntimeError('No evaluable scenes')
    summarize(rows,out,dict(mode=m.mode,split=a.split,config=vars(a),manifest_sha256=digest,
        latency_ms_per_scene_batch_normalized={'p50':float(np.percentile(lat,50)),'p95':float(np.percentile(lat,95))}))
    print(out/'metrics.json')
if __name__=='__main__':main()
