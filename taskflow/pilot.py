"""Observational response pilot: fixed ridge capacity and action-support diagnostics.
Not integrated into the rollout and NOT an interventional effect estimator.
"""
import argparse,collections
from pathlib import Path
import numpy as np
import torch
from .common import setup,loader,move,dump,manifest_hash
from .features import features,resource,unit,dot,perp
from .physics import inverse_target

MODES=('relative','map_raw','resource','raw','exposure','hybrid')

def design(b,mode,horizon,longitudinal=False,new_strata=False):
    x=b['x'][:,10];valid=b['valid'][:,10];h=unit(x[...,2])
    f=features(x,valid,b,mode)
    e=x[:,0]; en=b['x'][:,11,0]
    _,u,clip,km= inverse_target(e,en)
    # Same factual endpoint control proxy across all modes; scaled incremental action.
    a=(u-e[:,4:6])/x.new_tensor([1.,.025])
    a=a[:,:1] if longitudinal else a
    aa=a[:,None].expand(-1,x.shape[1],-1)
    # Include all modes' identical local agent physical context.
    local=torch.cat((x[...,3:4]/30,x[...,4:5]/5,x[...,5:6]/.22,b['size']/5),-1)
    z=torch.cat((torch.ones_like(local[...,:1]),local,f,aa,*[f*aa[...,j:j+1] for j in range(aa.shape[-1])]),-1)
    y=b['x'][:,10+horizon]
    yv=y[...,3]-x[...,3]
    d=y[...,:2]-x[...,:2]-.1*horizon*x[...,3:4]*h
    outcome=torch.stack((yv,dot(d,h),dot(d,perp(h))),-1)
    mask=valid&b['valid'][:,10+horizon]&(torch.ones_like(km[:,None]) if longitudinal else km[:,None]);mask=mask.clone();mask[:,0]=False
    if new_strata:
        from .features_v11 import geometry
        _,meta=geometry(x,valid,b)
    else:_,meta=resource(x,valid,b)
    dist=(x[...,:2]-e[:,None,:2]).norm(dim=-1)
    # Coarse pre-treatment support strata; physical roles only.
    cells=((meta['lane_id']>=0).long()*4+(meta['zone_mask']).long()*2+(dist<25).long())
    return z,outcome,mask,a,cells,clip

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--horizon',type=int,default=10);p.add_argument('--ridge',type=float,default=10.)
    p.add_argument('--modes',default=' '.join(MODES));p.add_argument('--longitudinal-only',action='store_true');p.add_argument('--max-batches',type=int,default=0);p.add_argument('--seed',type=int,default=17)
    a=p.parse_args();assert 1<=a.horizon<=80 and a.ridge>0
    modes=a.modes.split(); assert modes
    dev=setup(a.seed,a.device);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    stats={}; cells=collections.defaultdict(list);train_count=0;projection=[]
    with torch.no_grad():
        for j,b in enumerate(loader(a.data,'train',a.batch_size,a.workers)):
            if a.max_batches and j>=a.max_batches:break
            b=move(b,dev)
            for mode in modes:
                z,y,mask,action,cell,clip=design(b,mode,a.horizon,a.longitudinal_only,any(m.startswith("v11_") for m in modes))
                X=z[mask].double();Y=y[mask].double()
                if mode not in stats:stats[mode]=[X.T@X,X.T@Y,0]
                else:stats[mode][0]+=X.T@X;stats[mode][1]+=X.T@Y
                stats[mode][2]+=len(X)
                if mode==modes[0]:
                    train_count+=len(X);projection.extend(clip.cpu().numpy().tolist())
                    # Each scene contributes at most once per cell, preventing duplicate ego action inflation.
                    for i in range(len(action)):
                        for c in cell[i,mask[i]].unique().tolist():cells[int(c)].append(action[i].cpu().numpy())
    weights={m:torch.linalg.solve(v[0]+a.ridge*torch.eye(len(v[0]),device=dev,dtype=torch.float64),v[1]) for m,v in stats.items()}
    support={};hist={}
    for k,v in cells.items():
        x=np.stack(v);cov=np.atleast_2d(np.cov(x.T)) if len(x)>1 else np.zeros((x.shape[-1],x.shape[-1]))
        eig,vec=np.linalg.eigh(cov); hist[k]=collections.Counter(tuple(z) for z in np.floor((x.clip(-1,1)+1)*2.499).astype(int))
        support[str(k)]=dict(scene_cell_count=len(x),mean=x.mean(0).tolist(),covariance=cov.tolist(),eigenvalues=eig.tolist(),eigenvectors=vec.tolist(),effective_rank=int((eig>.01).sum()),occupied_bins=len(hist[k]))
    results={}
    from .data import Scenes
    for split in ('val','test_id','test_ood'):
        try:dl=loader(a.data,split,a.batch_size,a.workers)
        except ValueError:continue
        errors={m:[] for m in modes};supported={m:[] for m in modes};tot=0;covered=0
        for j,b in enumerate(dl):
            if a.max_batches and j>=a.max_batches:break
            b=move(b,dev)
            for mode in modes:
                z,y,mask,action,cell,_=design(b,mode,a.horizon,a.longitudinal_only,any(m.startswith("v11_") for m in modes))
                err=(z.double()@weights[mode]-y).abs().cpu().numpy()
                mask=mask.cpu().numpy();cell=cell.cpu().numpy()
                bins=np.floor((action.cpu().numpy().clip(-1,1)+1)*2.499).astype(int)
                for i in range(len(mask)):
                    if not mask[i].any():continue
                    ok=np.array([hist.get(int(c),{}).get(tuple(bins[i]),0)>=5 for c in cell[i]])&mask[i]
                    errors[mode].append(err[i,mask[i]].mean(0))
                    if ok.any():supported[mode].append(err[i,ok].mean(0))
                    if mode==modes[0]:tot+=int(mask[i].sum());covered+=int(ok.sum())
        results[split]={'support_agent_fraction':covered/max(1,tot),'agent_count':tot,
            'modes':{m:{'scene_count':len(errors[m]),'mae_dv_ds_dl':np.mean(errors[m],0).tolist() if errors[m] else None,
                     'supported_scene_count':len(supported[m]),'supported_mae_dv_ds_dl':np.mean(supported[m],0).tolist() if supported[m] else None} for m in modes}}
    dump(out/'pilot.json',dict(config=vars(a),manifest_sha256=manifest_hash(a.data),train_agent_count=train_count,
        proxy_projection_abs_mean=np.mean(projection,0).tolist(),support_cells=support,results=results,
        caveat='Conditional association, not causal response; single interval proxy; joint model masks low speed curvature, longitudinal model retains it; support bins are descriptive, not common support proof.'))
    print(out/'pilot.json')
if __name__=='__main__':main()
