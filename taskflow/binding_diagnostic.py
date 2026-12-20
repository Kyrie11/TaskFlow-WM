"""V2a model-usage diagnostic, not ground truth task recognition.
Compare learned controller to nominal-only; vary allowed speed anchor by +/-1 m/s
for initially resolved lane bindings. Never uses future labels to set anchors.
"""
import argparse
from pathlib import Path
import torch
from .common import setup,loader,move,load_model,dump,manifest_hash
from .binding import birth
from .model import rollout
from .evaluate import summarize

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--ckpt',required=True);p.add_argument('--out',required=True);p.add_argument('--split',default='test_id');p.add_argument('--device',default='auto');p.add_argument('--seed',type=int,default=17);p.add_argument('--horizon',type=int,default=20);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--workers',type=int,default=2);p.add_argument('--max-scenes',type=int,default=0);a=p.parse_args();assert 1<=a.horizon<=80
    dev=setup(a.seed,a.device);m,c=load_model(a.ckpt,dev);assert m.mode=='v2a_persistent';assert c['manifest_sha256']==manifest_hash(a.data)
    rows=[];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        for b in loader(a.data,a.split,a.batch_size,a.workers):
            b=move(b,dev);x=b['x'][:,10];valid=b['valid'][:,10];anchor=birth(x,valid,b);h=a.horizon
            mask=valid&(anchor['lane']>=0);mask[:,0]=False
            y=b['x'][:,11:11+h];obs=mask[:,None]&b['valid'][:,11:11+h]
            base=rollout(m,b,10,h,task_anchor=anchor)['x'];nom=rollout(m,b,10,h,task_anchor=anchor,nominal_only=True)['x']
            # speed anchor swap in declared allowable domain, not arbitrary future goal.
            plus=dict(anchor,speed=torch.where(mask,(anchor['speed']+1).clamp_max(35),anchor['speed']));minus=dict(anchor,speed=torch.where(mask,(anchor['speed']-1).clamp_min(0),anchor['speed']))
            yp=rollout(m,b,10,h,task_anchor=plus)['x'];ym=rollout(m,b,10,h,task_anchor=minus)['x']
            dv=yp[:,-1,:,3]-ym[:,-1,:,3];dp=(yp[:,-1,:,:2]-ym[:,-1,:,:2]).norm(dim=-1)
            for i,sid in enumerate(b['sid']):
                mm=obs[i];v=mask[i]
                if not mm.any():continue
                error=lambda q:float((q[i,...,:2]-y[i,...,:2]).norm(dim=-1)[mm].mean())
                rows.append(dict(sid=sid,layout=b['layout'][i],near_ego=True,eligible_agents=int(v.sum()),learned_ade=error(base),nominal_ade=error(nom),speed_anchor_delta_v=float(dv[i][v].mean()),speed_anchor_delta_v_abs=float(dv[i][v].abs().mean()),speed_anchor_direction=float((dv[i][v]>0).float().mean()),speed_anchor_delta_pos=float(dp[i][v].mean())))
                if a.max_scenes and len(rows)>=a.max_scenes:break
            if a.max_scenes and len(rows)>=a.max_scenes:break
    if not rows:raise RuntimeError('No eligible bound scenes')
    summarize(rows,out,dict(config=vars(a),mode=m.mode,manifest_sha256=manifest_hash(a.data),warning='Model usage diagnostic; birth anchors are geometric proxies, not intent labels.'))
if __name__=='__main__':main()
