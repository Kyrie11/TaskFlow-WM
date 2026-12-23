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
    p.add_argument('--matched',action='store_true',help='Matched endpoint pair only, 20 ticks')
    p.add_argument('--profile-suite',action='store_true',help='Add gradual and pulse acceleration; realized exposure need not match');p.add_argument('--max-scenes',type=int,default=64);p.add_argument('--samples',type=int,default=4)
    a=p.parse_args();assert 1<=a.horizon<=80 and a.samples>=1
    if a.matched and (a.horizon!=20 or a.profile_suite):
        p.error('Use --matched alone at --horizon 20')
    dev=setup(a.seed,a.device);m,c=load_model(a.ckpt,dev);ds=Scenes(a.toy_data,'test_id')
    if ds.manifest['dataset']!='synthetic-toy':raise ValueError('Use independent toy dataset only')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[];shape_rows=[]
    g=torch.Generator(device=dev).manual_seed(a.seed)
    with torch.no_grad():
        for i in range(min(len(ds),a.max_scenes)):
            item=ds[i];b=move({k:torch.from_numpy(v)[None] if isinstance(v,np.ndarray) else [v] for k,v in item.items()},dev)
            active=item['valid'][10].copy();active[0]=False
            # Only followers on ego lane are targeted; other agents included in all-agent error.
            target=active&(item['x'][10,:,0]<item['x'][10,0,0])&(abs(item['x'][10,:,1]-item['x'][10,0,1])<1)
            profiles=[('-2',-2.),('+2',2.)]
            if a.profile_suite:
                pulse=np.zeros(a.horizon);pulse[:max(1,a.horizon//2)]=2.
                profiles += [('gradual',1.),('pulse',pulse),('gradual_brake',-1.),('pulse_brake',-pulse)]
            if a.matched:
                from .profile_v13 import matched_pair,check_pair
                profiles=list(zip(('pulse_A','pulse_B'),matched_pair()))
            profile_cache={};shared_noise=[torch.randn((1,a.horizon,len(active),2),device=dev,generator=g) for _ in range(a.samples)] if (a.profile_suite or a.matched) else None
            for label,alt in profiles:
                truth,ego=paired(item,a.horizon,a.seed+1000+i,alt)
                eu=torch.from_numpy(ego).to(dev)
                preds=[]
                for s in range(a.samples):
                    noise=shared_noise[s] if shared_noise is not None else torch.randn((1,a.horizon,len(active),2),device=dev,generator=g)
                    N=rollout(m,b,10,a.horizon,noise=noise,ego_actions=eu[0:1])
                    F=rollout(m,b,10,a.horizon,noise=noise,ego_actions=eu[1:2])
                    Z=rollout(m,b,10,a.horizon,noise=noise,ego_actions=eu[1:2],freeze=N['u'])
                    preds.append(torch.stack((N['x'][0],F['x'][0],Z['x'][0])).cpu().numpy())
                pred=np.mean(preds,axis=0)
                if a.profile_suite or a.matched:profile_cache[label]=(truth,pred)
                row=dict(sid=f"{item['sid']}:{label}",layout='corridor',near_ego=True)
                R=truth[1]-truth[2];Rp=pred[1]-pred[2];rv=R[...,3];pv=Rp[...,3]
                # State contrasts across the entire trajectory, not just endpoint gap.
                row['response_path_velocity_mae']=float(abs(pv[:,active]-rv[:,active]).mean())
                row['response_path_position_mae']=float(np.linalg.norm(Rp[:,active,:2]-R[:,active,:2],axis=-1).mean())
                row['response_path_accel_mae']=float(abs(Rp[:,active,4]-R[:,active,4]).mean())
                row['response_path_curvature_mae']=float(abs(Rp[:,active,5]-R[:,active,5]).mean())
                row['response_path_zero_mae']=float(abs(rv[:,active]).mean())
                affected=active&(abs(rv).max(0)>.1);unaffected=active&(abs(rv).max(0)<.05)
                row['response_path_affected_mae']=float(abs(pv[:,affected]-rv[:,affected]).mean()) if affected.any() else None
                row['response_path_false_abs']=float(abs(pv[:,unaffected]).mean()) if unaffected.any() else None
                row['response_peak_velocity_mae']=float(abs(abs(pv[:,affected]).max(0)-abs(rv[:,affected]).max(0)).mean()) if affected.any() else None
                # Right-censored onset (horizon+1 tick) and separate missed detection.
                def onset(q):
                    hit=abs(q)>.1;return np.where(hit.any(0),hit.argmax(0)+1,a.horizon+1)
                row['response_onset_mae_s']=float(abs(onset(pv)[affected]-onset(rv)[affected]).mean()*.1) if affected.any() else None
                row['response_missed_onset_fraction']=float((onset(pv)[affected]>a.horizon).mean()) if affected.any() else None
                row['ego_realized_delta_v']=float(truth[1,-1,0,3]-truth[0,-1,0,3]);row['ego_realized_delta_s']=float(truth[1,-1,0,0]-truth[0,-1,0,0])
                row['ego_realized_peak_accel']=float(abs(truth[1,:,0,4]).max())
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
            if a.profile_suite or a.matched:
                contrasts=[('matched','pulse_A','pulse_B')] if a.matched else [('accelerate','gradual','pulse'),('brake','gradual_brake','pulse_brake')]
                for label,one,two in contrasts:
                    t0,p0=profile_cache[one];t1,p1=profile_cache[two];rt=(t1[1]-t1[2])-(t0[1]-t0[2]);rp=(p1[1]-p1[2])-(p0[1]-p0[2]);
                    if a.matched:
                        diff=check_pair(t0,t1)
                        if abs(p1[1,-1,0]-p0[1,-1,0]).max()>1e-4:raise RuntimeError('WM ego endpoints unmatched')
                    shape_rows.append(dict(sid=f"{item['sid']}:{label}",layout='corridor',near_ego=True,ego_endpoint_speed_difference=float(t1[1,-1,0,3]-t0[1,-1,0,3]),ego_endpoint_position_difference=float(t1[1,-1,0,0]-t0[1,-1,0,0]),truth_response_shape_velocity_abs=float(abs(rt[:,active,3]).mean()),pred_response_shape_velocity_abs=float(abs(rp[:,active,3]).mean()),response_shape_velocity_mae=float(abs(rp[:,active,3]-rt[:,active,3]).mean()),response_shape_accel_mae=float(abs(rp[:,active,4]-rt[:,active,4]).mean())))
                    if a.matched:
                        shape_rows[-1].update(ego_max_terminal_abs=float(diff.max()),first_follower_shape_mae=float(abs(rp[:,1,3]-rt[:,1,3]).mean()),first_follower_zero_mae=float(abs(rt[:,1,3]).mean()),parallel_shape_false_abs=float(abs(rp[:,4,3]).mean()) if len(active)>4 and active[4] else None)
    if a.profile_suite or a.matched:
        for label,_ in profiles:
            dest=out/'profiles'/label;dest.mkdir(parents=True,exist_ok=True);summarize([r for r in rows if r['sid'].endswith(':'+label)],dest,dict(mode=m.mode,config=vars(a),profile=label))
        dest=out/'shape_contrast';dest.mkdir(parents=True,exist_ok=True);summarize(shape_rows,dest,dict(mode=m.mode,config=vars(a),warning='Realized matched endpoints, shared noise, toy only.' if a.matched else 'Gradual vs pulse are not guaranteed matched realized endpoints; inspect endpoint differences. Shared noise across profiles.'))
    summarize(rows,out,dict(mode=m.mode,config=vars(a),warning='toy model transfer only, not real driver counterfactual identification'))
    print(out/'metrics.json')
if __name__=='__main__':main()
