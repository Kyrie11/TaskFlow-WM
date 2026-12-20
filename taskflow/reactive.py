"""Independent toy N/F/Z comparison, common initial state and frozen N controls."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .common import setup,move,load_model
from .data import Scenes
from .model import rollout
from .synthetic import paired
from .evaluate import summarize

def main():
    p=argparse.ArgumentParser();p.add_argument('--toy-data',required=True);p.add_argument('--ckpt',required=True);p.add_argument('--out',required=True)
    p.add_argument('--device',default='auto');p.add_argument('--seed',type=int,default=17);p.add_argument('--horizon',type=int,default=20)
    p.add_argument('--max-scenes',type=int,default=64);p.add_argument('--samples',type=int,default=4)
    a=p.parse_args();assert 1<=a.horizon<=80 and a.samples>=1
    dev=setup(a.seed,a.device);m,c=load_model(a.ckpt,dev);ds=Scenes(a.toy_data,'test_id')
    if ds.manifest['dataset']!='synthetic-toy':raise ValueError('Use independent toy dataset only')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    g=torch.Generator(device=dev).manual_seed(a.seed)
    with torch.no_grad():
        for i in range(min(len(ds),a.max_scenes)):
            item=ds[i];b=move({k:torch.from_numpy(v)[None] if isinstance(v,np.ndarray) else [v] for k,v in item.items()},dev)
            active=item['valid'][10].copy();active[0]=False
            # Only followers on ego lane are targeted; other agents included in all-agent error.
            target=active&(item['x'][10,:,0]<item['x'][10,0,0])&(abs(item['x'][10,:,1]-item['x'][10,0,1])<1)
            for alt in (-2.,2.):
                truth,ego=paired(item,a.horizon,a.seed+1000+i,alt)
                eu=torch.from_numpy(ego).to(dev)
                preds=[]
                for s in range(a.samples):
                    noise=torch.randn((1,a.horizon,len(active),2),device=dev,generator=g)
                    N=rollout(m,b,10,a.horizon,noise=noise,ego_actions=eu[0:1])
                    F=rollout(m,b,10,a.horizon,noise=noise,ego_actions=eu[1:2])
                    Z=rollout(m,b,10,a.horizon,noise=noise,ego_actions=eu[1:2],freeze=N['u'])
                    preds.append(torch.stack((N['x'][0],F['x'][0],Z['x'][0])).cpu().numpy())
                pred=np.mean(preds,axis=0)
                row=dict(sid=f"{item['sid']}:{alt:+g}",layout='corridor',near_ego=True)
                for tick in (1,5,10,20,40,80):
                    if tick>a.horizon:continue
                    z=tick-1; k=f'{tick/10:g}s'
                    # Agent-only signed velocity contrast. Gap contrast includes direct mechanical movement.
                    gt=truth[:,z,:,3]; pr=pred[:,z,:,3]
                    R=gt[1]-gt[2]; Rp=pr[1]-pr[2]
                    row['R_velocity_mae_'+k]=float(np.mean(abs(Rp[active]-R[active])))
                    row['R_follower_velocity_mae_'+k]=float(np.mean(abs(Rp[target]-R[target]))) if target.any() else None
                    keep=target&(abs(R)>.1)
                    row['R_direction_accuracy_'+k]=float(np.mean(np.sign(Rp[keep])==np.sign(R[keep]))) if keep.any() else None
                    row['R_nontrivial_count_'+k]=int(keep.sum())
                    # Nonreactive baseline and false response on nearly unresponsive actors.
                    row['zero_R_velocity_mae_'+k]=float(np.mean(abs(R[active])))
                    row['zero_R_follower_velocity_mae_'+k]=float(np.mean(abs(R[target]))) if target.any() else None
                    unaffected=active&(abs(R)<.05);affected=active&(abs(R)>.1)
                    row['unaffected_pred_abs_'+k]=float(np.mean(abs(Rp[unaffected]))) if unaffected.any() else None
                    row['affected_R_mae_'+k]=float(np.mean(abs(Rp[affected]-R[affected]))) if affected.any() else None
                    row['affected_count_'+k]=int(affected.sum())
                    row['affected_signed_bias_'+k]=float(np.mean((Rp[affected]-R[affected])*np.sign(R[affected]))) if affected.any() else None
                    row['positive_direction_accuracy_'+k]=float(np.mean(Rp[keep&(R>0)]>0)) if (keep&(R>0)).any() else None
                    row['negative_direction_accuracy_'+k]=float(np.mean(Rp[keep&(R<0)]<0)) if (keep&(R<0)).any() else None
                    gp=pred[:,z,0,0,None]-pred[:,z,:,0];gg=truth[:,z,0,0,None]-truth[:,z,:,0]
                    for label,ii,jj in [('T',1,0),('D',2,0),('R',1,2)]:
                        row[f'{label}_gap_mae_{k}']=float(np.mean(abs((gp[ii]-gp[jj]-gg[ii]+gg[jj])[target]))) if target.any() else None
                    row['truth_R_velocity_abs_'+k]=float(np.mean(abs(R[active])))
                    row['pred_R_velocity_abs_'+k]=float(np.mean(abs(Rp[active])))
                row['early_non_ego_state_max_abs']=float(np.max(abs(pred[1,0,active]-pred[0,0,active])))
                rows.append(row)
    summarize(rows,out,dict(mode=m.mode,config=vars(a),warning='toy model transfer only, not real driver counterfactual identification'))
    print(out/'metrics.json')
if __name__=='__main__':main()
