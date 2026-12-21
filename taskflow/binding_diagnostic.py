"""V2a model-usage diagnostic, not ground truth task recognition.
Compare learned controller to nominal-only; vary allowed speed anchor by +/-1 m/s
for initially resolved lane bindings. Never uses future labels to set anchors.
"""
import argparse
from pathlib import Path
import torch
from .common import setup,loader,move,load_model,dump,manifest_hash
from .binding import birth,anchored
from .physics import inverse_target
from .features import dot,perp
from .model import rollout
from .evaluate import summarize

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--ckpt',required=True);p.add_argument('--out',required=True);p.add_argument('--split',default='test_id');p.add_argument('--device',default='auto');p.add_argument('--seed',type=int,default=17);p.add_argument('--horizon',type=int,default=20);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--workers',type=int,default=2);p.add_argument('--all-anchors',action='store_true');p.add_argument('--max-scenes',type=int,default=0);a=p.parse_args();assert 1<=a.horizon<=80
    dev=setup(a.seed,a.device);m,c=load_model(a.ckpt,dev);assert m.mode in ('v2a_persistent','v2b_feature_persistent');assert c['manifest_sha256']==manifest_hash(a.data)
    rows=[];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        for b in loader(a.data,a.split,a.batch_size,a.workers):
            b=move(b,dev);x=b['x'][:,10];valid=b['valid'][:,10];anchor=birth(x,valid,b);h=a.horizon
            mask=valid&(anchor['lane']>=0);mask[:,0]=False
            y=b['x'][:,11:11+h];obs=mask[:,None]&b['valid'][:,11:11+h]
            base=rollout(m,b,10,h,task_anchor=anchor)['x'];nom=rollout(m,b,10,h,task_anchor=anchor,nominal_only=True)['x']
            # speed anchor swap in declared allowable domain, not arbitrary future goal.
            focal=mask&(mask.long().cumsum(1)==1)
            plus=dict(anchor,speed=torch.where(focal,(anchor['speed']+1).clamp_max(35),anchor['speed']));minus=dict(anchor,speed=torch.where(focal,(anchor['speed']-1).clamp_min(0),anchor['speed']))
            yp=rollout(m,b,10,h,task_anchor=plus)['x'];ym=rollout(m,b,10,h,task_anchor=minus)['x']
            dv=yp[:,-1,:,3]-ym[:,-1,:,3];dp=(yp[:,-1,:,:2]-ym[:,-1,:,:2]).norm(dim=-1)
            # Teacher-forced feasibility of fixed geometric anchor: diagnostic only.
            good=[];inside=[];resolved=[];front_res=[]
            for j in range(h):
                xx=b['x'][:,10+j];yy=b['x'][:,11+j];vv=b['valid'][:,10+j]&valid
                _,lo,hi,d=anchored(xx,vv,b,anchor);_,u,clip,km=inverse_target(xx,yy)
                eligible=mask&vv&b['valid'][:,11+j]&d['resolved'];g=torch.stack((eligible,eligible&km),-1)&(clip<xx.new_tensor([.25,.005]))
                good.append(g);inside.append(g&(u>=lo-1e-5)&(u<=hi+1e-5));resolved.append(d['resolved']);front_res.append(d['front_resolved'])
            good=torch.stack(good,1);inside=torch.stack(inside,1);resolved=torch.stack(resolved,1);front_res=torch.stack(front_res,1)
            if a.all_anchors:
                gapmask=focal&(anchor['front']>=0);gp=dict(anchor,gap=torch.where(gapmask,(anchor['gap']+2).clamp_max(35),anchor['gap']));gm=dict(anchor,gap=torch.where(gapmask,(anchor['gap']-2).clamp_min(3),anchor['gap']))
                gapdv=rollout(m,b,10,h,task_anchor=gp)['x'][:,-1,:,3]-rollout(m,b,10,h,task_anchor=gm)['x'][:,-1,:,3]
                lp=dict(anchor,lateral=torch.where(focal,(anchor['lateral']+.5).clamp_max(1.5),anchor['lateral']));lm=dict(anchor,lateral=torch.where(focal,(anchor['lateral']-.5).clamp_min(-1.5),anchor['lateral']))
                from .features_v11 import geometry
                _,geo=geometry(x,valid,b,bound_lane=anchor['lane']);latdp=dot(rollout(m,b,10,h,task_anchor=lp)['x'][:,-1,:,:2]-rollout(m,b,10,h,task_anchor=lm)['x'][:,-1,:,:2],perp(geo['t']))
            for i,sid in enumerate(b['sid']):
                mm=obs[i];v=focal[i]
                if not mm.any():continue
                error=lambda q:float((q[i,...,:2]-y[i,...,:2]).norm(dim=-1)[mm].mean())
                row=dict(sid=sid,layout=b['layout'][i],near_ego=bool(((x[i,:,:2]-x[i,0,:2]).norm(dim=-1)<25)[v].any()),eligible_agents=int(mask[i].sum()),focal_agents=int(v.sum()),other_agent_delta_v_abs=float(dv[i][mask[i]&~v].abs().mean()) if (mask[i]&~v).any() else None,learned_ade=error(base),nominal_ade=error(nom),speed_anchor_delta_v=float(dv[i][v].mean()),speed_anchor_delta_v_abs=float(dv[i][v].abs().mean()),speed_anchor_direction=float((dv[i][v]>0).float().mean()),speed_anchor_delta_pos=float(dp[i][v].mean()),logged_reliable_accel_count=int(good[i,...,0].sum()),logged_reliable_curvature_count=int(good[i,...,1].sum()),logged_accel_within_task_fraction=float(inside[i,...,0].sum()/good[i,...,0].sum()) if good[i,...,0].any() else None,logged_curvature_within_task_fraction=float(inside[i,...,1].sum()/good[i,...,1].sum()) if good[i,...,1].any() else None,logged_lane_resolved_fraction=float(resolved[i][mm].float().mean()))
                if a.all_anchors:row.update(gap_anchor_delta_v=float(gapdv[i][gapmask[i]].mean()) if gapmask[i].any() else None,lateral_anchor_delta_pos=float(latdp[i][v].mean()))
                rows.append(row)
                if a.max_scenes and len(rows)>=a.max_scenes:break
            if a.max_scenes and len(rows)>=a.max_scenes:break
    if not rows:raise RuntimeError('No eligible bound scenes')
    summarize(rows,out,dict(config=vars(a),mode=m.mode,manifest_sha256=manifest_hash(a.data),warning='Model usage diagnostic; birth anchors are geometric proxies, not intent labels.'))
if __name__=='__main__':main()
