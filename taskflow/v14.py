"""Short-horizon diagnostics. No latent task supervision and no access to a future action."""
import torch

def initial(b,start,mode):
    from .control_probe import causal_state
    x=b['x'][:,start]
    if mode!='v13_velocity_init' and not mode.startswith(('v14_','v2d_')):return x
    sl=slice(max(0,start-4),start+1)
    q=causal_state(b['x'][:,sl],b['valid'][:,sl])
    # In k-only the curvature estimate is the one from the full filter, with
    # its own speed threshold. Other channels remain unchanged.
    cols={'v14_v':[3],'v14_a':[4],'v14_va':[3,4],'v14_k':[5]}.get(mode,[3,4,5])
    y=x.clone()
    for j in cols:y[:,1:,j]=q[:,1:,j]
    return y

def local_features(x,mask,b,kind):
    from .features_v11 import context
    f=context(x,mask,b,'v11_exposure')
    other=mask.clone();other[:,0]=False
    e=f[...,32:]*other[...,None]
    if kind=='permuted':
        # Negative control: cyclic permutation of complete exposure vectors
        # among valid non-ego slots, preserving the per-scene multiset.
        n=mask.size(1)
        order=torch.arange(n,device=x.device).expand_as(mask).masked_fill(~other,n).sort(1).values
        rank=other.long().cumsum(1)%other.sum(1,keepdim=True).clamp_min(1)
        j=order.gather(1,rank).clamp_max(n-1)
        e=e.gather(1,j[...,None].expand_as(e))*other[...,None]
    if kind in ('front','reverse'):
        # Geometry, not an outcome label. Only a direct same-lane neighbor.
        e=e*e[...,6 if kind=='front' else 7,None]
    return torch.cat([f[...,:32],e],-1)

def basis(e,kind):
    # Centered exposure variations. Masks themselves are in the common base.
    d=e[...,[0,1,2,3,4,5,8,9,10,11,12,14]]
    if kind=='surface_off':return e.new_zeros((*e.shape[:-1],16))
    extra=torch.stack([d[...,2]**2,d[...,5]**2,d[...,0]*d[...,1],d[...,6]*d[...,7]],-1)
    if kind!='quadratic':extra=extra*0
    return torch.cat([d,extra],-1)

def lag_features(phi, e, x, b, memory):
    # Only transfer an exposure vector if it referred to the very same
    # Ego-front and lane relation. This is an exposure lag, not a delay of
    # all observations. Public attention / state are still current.
    from .features_v11 import geometry
    _,geo=geometry(x,memory['valid'],b)
    front=e[...,6:7];lane=geo['lane_id']
    q=memory['queue'];q.append((front*phi,lane))
    if len(q)>6:q.pop(0)
    taps=[]
    for i in (0,1,3,5):
        if i>=len(q):taps.append(torch.zeros_like(phi));continue
        value,old=q[-1-i]
        same=(lane==old)&(lane>=0)
        taps.append(value*front*same[...,None])
    return torch.stack(taps,dim=-2)
