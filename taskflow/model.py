import torch
from torch import nn
from .features import features,DIM
from .physics import decode,inverse_target,step,wrap

class WorldModel(nn.Module):
    def __init__(self,mode='relative',hidden=96):
        super().__init__(); self.mode=mode;self.hidden=hidden
        self.hist=nn.Sequential(nn.Linear(11,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.gru=nn.GRUCell(hidden,hidden)
        self.context=nn.Sequential(nn.Linear(DIM+hidden,hidden),nn.SiLU(),nn.LayerNorm(hidden))
        self.attn=nn.MultiheadAttention(hidden,4,batch_first=True)
        self.head=nn.Sequential(nn.Linear(hidden*2,hidden),nn.SiLU(),nn.Linear(hidden,4))
    def update(self,x,mask,b,h):
        ego=torch.zeros_like(mask,dtype=x.dtype);ego[:,0]=1
        z=torch.cat((x[...,:2]/50,x[...,2:3].sin(),x[...,2:3].cos(),x[...,3:4]/30,
                     x[...,4:5]/5,x[...,5:6]/.22,b['size']/5,ego[...,None],mask[...,None]),-1)
        z=self.hist(z)*mask[...,None]
        hnew=self.gru(z.flatten(0,1),h.flatten(0,1)).reshape_as(h)
        return torch.where(mask[...,None],hnew,h)
    def init(self,b,start):
        x=b['x'];h=x.new_zeros((*x.shape[0:1],x.shape[2],self.hidden))
        for t in range(max(0,start-10),start):
            h=self.update(x[:,t],b['valid'][:,t],b,h)
        return h
    def decide(self,x,mask,b,h):
        h=self.update(x,mask,b,h)
        z=self.context(torch.cat((h,features(x,mask,b,self.mode)),-1))
        a,_=self.attn(z,z,z,key_padding_mask=~mask,need_weights=False)
        out=self.head(torch.cat((z,a),-1))
        return out[...,:2],out[...,2:].clamp(-3,1),h

def rollout(model,b,start,steps,noise=None,ego_actions=None,freeze=None,replay_ego=False):
    x=b['x'][:,start]; mask=b['valid'][:,start]; h=model.init(b,start)
    if not mask[:,0].all():raise ValueError('Ego must be valid at rollout start')
    ys=[]; us=[]; mus=[]; logs=[]; xs=[]
    for j in range(steps):
        xs.append(x)
        mu,log,h=model.decide(x,mask,b,h)
        z=mu if noise is None else mu+log.exp()*noise[:,j]
        u=decode(x,z)
        if freeze is not None:u=torch.cat((u[:,:1],freeze[:,j,1:]),1)
        if ego_actions is None:
            # Inverse proxy is used ONLY by integrator, never decide().
            _,eu,_,_=inverse_target(b['x'][:,start+j,0],b['x'][:,start+j+1,0])
        else:eu=ego_actions[:,j]
        u=torch.cat((eu[:,None],u[:,1:]),1)
        y=step(x,u)
        if replay_ego:y=torch.cat((b['x'][:,start+j+1,:1],y[:,1:]),1)
        y=torch.where(mask[...,None],y,x)
        ys.append(y);us.append(u);mus.append(mu);logs.append(log)
        x=y
    return dict(x=torch.stack(ys,1),u=torch.stack(us,1),mu=torch.stack(mus,1),log=torch.stack(logs,1),pre=torch.stack(xs,1))

def train_loss(model,b,start,steps):
    r=rollout(model,b,start,steps)
    y=b['x'][:,start+1:start+steps+1]; x=b['x'][:,start:start+steps]
    m=b['valid'][:,start,None]&b['valid'][:,start+1:start+steps+1]&b['valid'][:,start:start+steps]
    m=m.clone();m[:,:,0]=False
    denom=m.sum().clamp_min(1)
    # Proxy controls supervised only at the first factual state; not on mismatched rollout states.
    z,_,clip,km=inverse_target(x[:,0],y[:,0])
    mu,log=r['mu'][:,0],r['log'][:,0]
    mask=torch.stack((m[:,0],m[:,0]&km),-1)
    nll=(.5*((z-mu)*(-log).exp()).square()+log)
    nll=(nll*mask).sum()/mask.sum().clamp_min(1)
    pred=r['x']
    e=(pred[...,:2]-y[...,:2]).square().sum(-1).clamp_min(1e-8).sqrt()
    v=(pred[...,3]-y[...,3]).abs()
    angle=wrap(pred[...,2]-y[...,2]).abs()
    motion=((torch.nn.functional.smooth_l1_loss(e,torch.zeros_like(e),reduction='none')+
             .3*v+.2*angle)*m).sum()/denom
    loss=nll+.5*motion
    return loss,{'loss':loss.detach().item(),'proxy_nll':nll.detach().item(),'motion':motion.detach().item(),
                 'projection_error':(clip*mask).sum().detach().item()/max(1,mask.sum().item()),'count':int(denom)}
