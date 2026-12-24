"""Batch explicit N/F/Z experiments, preserving the order of RNG calls.
Z uses independent vehicle kinematics: copy F ego, N non-ego. This shortcut
is invalid if physical interaction, collision projection, or feedback reaches
the integrator after non-ego decisions are frozen.
"""
import torch
import numpy as np
from .model import rollout
from .synthetic import paired

def collate(items):
    from torch.utils.data import default_collate
    return default_collate([{k:(str(v) if k in ('sid','layout') else v) for k,v in it.items()} for it in items])

def duplicate(b,n):
    return {k:(v.repeat((n,)+(1,)*(v.ndim-1)) if torch.is_tensor(v) else v*n) for k,v in b.items()}

def sample_batch(m,b,h,noise,logged=False):
    s,B=noise.shape[:2]
    r=rollout(m,duplicate(b,s),10,h,noise=noise.flatten(0,1),replay_ego=logged)
    return r['x'].unflatten(0,(s,B))

def batches(m,ds,a,dev,g,profiles,pairer=paired):
    from torch.utils.data import default_collate
    from .common import move
    stop=min(len(ds),a.max_scenes)
    for start in range(0,stop,a.scene_batch):
        items=[ds[i] for i in range(start,min(start+a.scene_batch,stop))]
        b=move(collate(items),dev)
        B=len(items);S=a.samples;N=b['x'].size(2);H=a.horizon;P=len(profiles)
        truths=[];actions=[];noises=[]
        for i,it in enumerate(items):
            q=[pairer(it,H,a.seed+1000+start+i,alt) for _,alt in profiles]
            truths.append([j[0] for j in q]);actions.append([j[1] for j in q])
            def draw():return torch.stack([torch.randn((1,H,N,2),device=dev,generator=g)[0] for _ in range(S)])
            if a.matched or a.profile_suite:noises.append(draw()[None].expand(P,-1,-1,-1,-1))
            else:noises.append(torch.stack([draw() for _ in profiles]))
        noise=torch.stack(noises,dim=2) # P,S,B,H,N,2
        ego=torch.as_tensor(np.array(actions),device=dev).permute(1,2,0,3,4)
        eu=ego[:,:,None].expand(P,2,S,B,H,2).flatten(0,3)
        nz=noise[:,None].expand(P,2,S,B,H,N,2).flatten(0,3)
        r=rollout(m,duplicate(b,P*2*S),10,H,noise=nz,ego_actions=eu)
        x=r['x'].reshape(P,2,S,B,H,N,6)
        frozen=torch.cat((x[:,1,:,:,:,:1],x[:,0,:,:,:,1:]),dim=-2)
        q=torch.cat([x,frozen[:,None]],1).permute(3,0,2,1,4,5,6).cpu().numpy().mean(2)
        for i,it in enumerate(items):
            yield it,[(label,truths[i][j],q[i,j]) for j,(label,_) in enumerate(profiles)]

def serial(m,ds,a,dev,g,profiles):
    from .common import move
    from torch.utils.data import default_collate
    for i in range(min(len(ds),a.max_scenes)):
        it=ds[i];b=move(collate([it]),dev)
        def draw():return torch.randn((1,a.horizon,len(it['ids']),2),device=dev,generator=g)
        shared=[draw() for _ in range(a.samples)] if (a.matched or a.profile_suite) else None
        rows=[]
        for label,alt in profiles:
            truth,ego=paired(it,a.horizon,a.seed+1000+i,alt);eu=torch.from_numpy(ego).to(dev);preds=[]
            for s in range(a.samples):
                z=shared[s] if shared is not None else draw()
                n=rollout(m,b,10,a.horizon,noise=z,ego_actions=eu[0:1])
                f=rollout(m,b,10,a.horizon,noise=z,ego_actions=eu[1:2])
                frozen=rollout(m,b,10,a.horizon,noise=z,ego_actions=eu[1:2],freeze=n['u'])
                preds.append(torch.stack([r['x'][0] for r in (n,f,frozen)]).cpu().numpy())
            rows.append((label,truth,np.mean(preds,axis=0)))
        yield it,rows
