"""Unseen controlled longitudinal rule. Diagnostic only. No human labels.
Build a fresh history for each world. The neutralizer control keeps history
identical to the reactive one and removes coupling only after the fork.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import sys,torch,numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from taskflow.synthetic import item,integrate
from taskflow.profile_v13 import matched_pair,check_pair
from taskflow.fast_eval import batches
from taskflow.common import load_model

def control(x,prev,a,eps,active=True):
    # Independent nonlinear desired-spacing law, delayed relative observation.
    u=np.zeros((8,2),np.float32);u[0,0]=a
    for i in range(1,5):
        v=x[i,3];acc=1.8*(1-(v/16.)**4)
        if active:
            dx=prev[:5,0]-prev[i,0]
            front=(dx>0)&(abs(prev[:5,1]-prev[i,1])<1.)
            if front.any():
                j=np.where(front,dx,np.inf).argmin()
                goal=2.+max(0.,1.1*v+v*(v-prev[j,3])/4.5)
                acc-=1.8*(goal/max(.5,dx[j]-4.5))**2
        u[i,0]=acc+eps[i]
    u[:,0]=np.clip(u[:,0],np.maximum(-6,x[:,4]-1),np.minimum(4,x[:,4]+1))
    return u

def prefix(i):
    d=item(710000+i);x=d['x'];rng=np.random.default_rng(92001+i)
    a=rng.uniform(-1.5,1.5)
    for j in range(10):
        x[j+1]=integrate(x[j],control(x[j],x[max(0,j-3)],a,rng.normal(0,.08,8)))
    x[:11,:5,:2]-=x[10,0,:2].copy()
    x[11:]=0;d['valid'][11:]=False
    return d

def truth(d,h,seed,alt,lag=3):
    eps=np.random.default_rng(seed).normal(0,.08,(h,8))
    actions=[];xs=[]
    for j in range(2):
        path=list(d['x'][:11]);us=[]
        for t in range(h):
            a=0 if j==0 else (alt if np.isscalar(alt) else alt[t])
            u=control(path[-1],path[-1-lag],a,eps[t])
            path.append(integrate(path[-1],u));us.append(u[0])
        actions.append(us);xs.append(np.array(path[11:]))
    frozen=xs[0].copy();frozen[:,0]=xs[1][:,0]
    return np.stack([*xs,frozen]),np.array(actions)

def run(a,b,out,lag=3,stage=False,frozen_lag=False,amplitude=False):
    torch.set_num_threads(1)
    ds=[prefix(i) for i in range(64)]
    args=NS(samples=4,seed=17,horizon=20,matched=True,profile_suite=False,scene_batch=16,max_scenes=64)
    rows=[]
    profiles=list(zip(('brake','accelerate','A','B'),[-2.,2.,*matched_pair()]))
    import json,functools
    cfg=json.loads((a/'launch_config.json').read_text()) if stage else None
    modes=cfg['modes'].copy() if stage else ['v13_velocity_init','v14_context','v14_surface_off','v14_linear','v14_quadratic','v14_front_linear']
    if 'v14_front_linear' in modes:modes.append('frozen_off')
    if frozen_lag:modes=['fixed_lag3']
    if amplitude:modes=['gain','burnin']
    for mode in modes:
        for seed in (cfg['seeds'] if stage else [17,29,43]):
            root=b if mode in ('v14_context','v14_front_linear','frozen_off','fixed_lag3','gain','burnin') else a
            model='v14_front_linear' if mode in ('frozen_off','fixed_lag3','gain','burnin') else mode
            folder=a/f'seed_{seed}' if stage else root/str(seed)
            m,_=load_model(folder/model/'train/best.pt','cpu')
            if mode=='frozen_off':m.variant='surface_off'
            if mode=='fixed_lag3':m.variant='front_lag3'
            if amplitude:m.stress_control=mode
            with torch.no_grad():
                it=batches(m,ds,args,'cpu',torch.Generator().manual_seed(17),profiles,functools.partial(truth,lag=lag))
                for i,(_,q) in enumerate(it):
                    check_pair(q[2][1],q[3][1])
                    assert abs(q[2][2][1,-1,0]-q[3][2][1,-1,0]).max()<1e-4
                    def R(x):return x[1,:,1:5,3]-x[2,:,1:5,3]
                    paths=[(k,R(gt),R(pred)) for k,gt,pred in q]
                    paths=[*paths[:2],('matched',paths[3][1]-paths[2][1],paths[3][2]-paths[2][2])]
                    for tag,y,p in paths:
                        assert np.all(y[:,2:]==0)
                        rows.append(dict(mode=mode,seed=seed,sid=i,tag=tag,mae=abs(p-y).mean(),zero=abs(y).mean(),
                          first=abs(p[:,0]-y[:,0]).mean(),second=abs(p[:,1]-y[:,1]).mean(),
                          negative=abs(p[:,2:]).mean(),silent=abs(p).mean()))
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows)
    df['lag']=lag
    df.to_csv(out/'stress_scenes.csv',index=False)
    means=df.groupby(['mode','tag']).mean().drop(columns=['seed','sid','lag'])
    means.to_csv(out/'stress.csv');print(means.round(5).to_string())
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('a',type=Path);p.add_argument('b',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--lag',choices=[0,3],type=int,default=3)
    p.add_argument('--stage',action='store_true',help='use completed stage directory from argument a, ignore b')
    p.add_argument('--frozen-lag',action='store_true')
    p.add_argument('--amplitude',action='store_true')
    run(**vars(p.parse_args()))
