"""Dataset coverage and proxy-reconstruction audit (not model evaluation)."""
import argparse,collections
from pathlib import Path
import numpy as np
import torch
from .common import setup,loader,move,dump,manifest_hash
from .features import resource
from .physics import inverse_target,step

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-batches',type=int,default=0);p.add_argument('--seed',type=int,default=17)
    a=p.parse_args();dev=setup(a.seed,a.device);results={}
    with torch.no_grad():
        for split in ('train','val','test_id','test_ood'):
            try:dl=loader(a.data,split,a.batch_size,a.workers)
            except ValueError:continue
            counts=collections.Counter(); proj=[];err=[]
            for j,b in enumerate(dl):
                if a.max_batches and j>=a.max_batches:break
                b=move(b,dev);x=b['x'][:,10];valid=b['valid'][:,10];active=valid.clone();active[:,0]=False
                _,m=resource(x,valid,b)
                counts.update(scenes=len(x),agents=int(active.sum()),null_lane=int((active&(m['lane_id']<0)).sum()),
                              front=int((active&(m['front_id']>=0)).sum()),rear=int((active&(m['rear_id']>=0)).sum()),
                              conflict=int((active&m['zone_mask']).sum()),null_map=int((~b['lane_mask'].any(1)).sum()),
                              lane_cap_reached=int(b['lane_mask'].all(1).sum()),agent_cap_reached=int(valid.all(1).sum()))
                for layout in b['layout']:counts[layout]+=1
                y=b['x'][:,11];mask=active&b['valid'][:,11]
                _,u,c,km=inverse_target(x,y)
                counts['proxy_agent_count']+=int(mask.sum());counts['curvature_identifiable']+=int((mask&km).sum())
                proj.extend(c[mask].cpu().numpy().tolist())
                err.extend((step(x,u)[...,:2]-y[...,:2]).norm(dim=-1)[mask].cpu().numpy().tolist())
            n=max(1,counts['agents'])
            results[split]=dict(counts, null_lane_fraction=counts['null_lane']/n,front_fraction=counts['front']/n,
                rear_fraction=counts['rear']/n,conflict_fraction=counts['conflict']/n,
                projection_mean_a_k=np.mean(proj,0).tolist() if proj else None,
                inverse_one_tick_pose_error_m_p50_p95=np.percentile(err,[50,95]).tolist() if err else None)
    dump(a.out,dict(config=vars(a),manifest_sha256=manifest_hash(a.data),splits=results))
    print(a.out)
if __name__=='__main__':main()
