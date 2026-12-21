"""Diagnose conflict coverage by stage; no annotation means no precision/recall claim."""
import argparse,collections
import torch
from .common import setup,loader,move,dump,manifest_hash
from .features_v11 import context
from .exposure_v12 import shared_zone
from .features import dot,perp

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--workers',type=int,default=2);p.add_argument('--max-batches',type=int,default=0);a=p.parse_args();dev=setup(17,a.device);results={}
 with torch.no_grad():
  for split in ('train','val','test_id','test_ood'):
   try:dl=loader(a.data,split,a.batch_size,a.workers)
   except ValueError:continue
   c=collections.Counter()
   for j,b in enumerate(dl):
    if a.max_batches and j>=a.max_batches:break
    b=move(b,dev);x=b['x'][:,10];valid=b['valid'][:,10];active=valid.clone();active[:,0]=False
    _,m,old=context(x,valid,b,'v11_exposure',return_meta=True);zone,ok,d=shared_zone(x,valid,b,m)
    c.update(scenes=len(x),agents=int(active.sum()),lane_valid=int((active&m['lane_ok']).sum()),ego_lane_valid_scenes=int(m['lane_ok'][:,0].sum()),map_cap_scenes=int(b['lane_mask'].all(1).sum()),zone_cap_scenes=int(b['conflict_mask'].all(1).sum()),zone_candidates=int(b['conflict_mask'].sum()))
    for k in ('any_candidate','both_lanes','own_pair','shared_pair','approach'):c[k]+=int((active&d[k]).sum())
    c['old_role']+=int((active&(old[...,13]>0)).sum());c['shared_not_old_role']+=int((active&ok&~(old[...,13]>0)).sum())
    c['shared_moving']+=int((active&ok&(x[...,3]>1)&(x[:,0:1,3]>1)).sum())
    c['shared_nearest_mismatch']+=int((active&ok&((zone-m['zone']).norm(dim=-1)>.1)).sum())
    if 'conflict_lane_ids' in b:
     ids=b['conflict_lane_ids'];exists=((ids[...,None]==b['lane_ids'][:,None,None,:])&b['lane_mask'][:,None,None,:]).any(-1)
     c['pair_both_ids_in_crop']+=int((exists.all(-1)&b['conflict_mask']).sum());c['pair_bad_ids']+=int(((ids<0).any(-1)&b['conflict_mask']).sum())
   results[split]={'counts':dict(c),'agent_fractions':{k:c[k]/max(c['agents'],1) for k in ('lane_valid','any_candidate','both_lanes','own_pair','shared_pair','approach','old_role','shared_not_old_role','shared_moving','shared_nearest_mismatch')}}
 dump(a.out,dict(config=vars(a),manifest_sha256=manifest_hash(a.data),splits=results,warning='Coverage funnel, not annotation-based correctness; shared pair requires exact current lane IDs; successor topology not implemented.'))
if __name__=='__main__':main()
