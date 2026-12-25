"""Factorial reference / response probes. Only the explicit oracle arm can
read post-window reference codes. The controller never sees labels or losses.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .features_v11 import context
from .episodes15 import candidates
from .model import WorldModel

REF='base coverage type flat oracle wrong shuffle pin refresh online latent'.split()
SURF='off mask shared linear quad split local task present'.split()

def one(code,x):
    # No max-index synchronization on CUDA.
    return (code[...,None]==torch.arange(x.size(1)+1,device=x.device)).to(x.dtype)

def relative(x):
    d=x[:,None,:,:2]-x[:,:,None,:2];yaw=x[:,:,None,2]
    c=yaw.cos();s=yaw.sin()
    dv=x[:,None,:,3]-x[:,:,None,3]
    return torch.stack([(d[...,0]*c+d[...,1]*s)/40,(d[...,1]*c-d[...,0]*s)/6,dv/10,
                        (x[:,None,:,2]-yaw).cos()],-1).clamp(-4,4)

def readout(x,p,ref):
    mass=p.sum(-1);lead=p[...,1:].sum(-1)
    if ref=='coverage':lead=lead*0
    if ref in ('coverage','type','base'):v=x.new_zeros((*lead.shape,4))
    else:v=(p[...,1:,None]*relative(x)).sum(-2)
    return torch.cat([mass[...,None],lead[...,None],v],-1)

class Probe(nn.Module):
    def __init__(self,h,ref,surf):
        super().__init__()
        self.ref=ref;self.surf=surf
        self.router=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))
        self.null=nn.Linear(3,1)
        self.res=nn.Sequential(nn.Linear(2*h+6,64),nn.SiLU(),nn.Linear(64,2))
        self.coef=nn.Linear(2*h+6,4)
        for mod in (self.res[-1],self.coef):
            nn.init.zeros_(mod.weight);nn.init.zeros_(mod.bias)

    def select(self,x,valid,aux):
        r=self.ref;logits=None
        if r=='base':p=x.new_zeros((*valid.shape,x.size(1)+1))
        elif r in ('pin','refresh','latent'):
            code=aux['anchor']
            p=one(code,x)
            if r=='latent':
                mass=aux['prior'].to(x)*code.gt(0)
                p=torch.cat([(1-mass[...,None])*code.ge(0)[...,None],mass[...,None]*p[...,1:]],-1)
        elif r=='online':
            ok,_=candidates(x,valid)
            hist=torch.stack([x[...,3]/20,x[...,4]/5,aux['anchor'].gt(0).float()],-1)
            z=torch.cat([relative(x),hist[:,:,None].expand(-1,-1,x.size(1),-1),
                        one(aux['anchor'],x)[...,1:,None]],-1)
            logits=torch.cat([self.null(hist),self.router(z).squeeze(-1).masked_fill(~ok,-1e4)],-1)
            p=logits.softmax(-1)
        else:p=one(aux[r if r in ('wrong','shuffle') else 'target'],x)
        active=valid.clone();active[:,0]=False
        return p*active[...,None],logits

    def forward(self,h,x,valid,b,memory):
        p=b['ref15'];r=self.ref;s=self.surf
        if r=='refresh' or s!='off':
            _,g,e=context(x,valid,b,'v11_exposure',return_meta=True,cache15=memory.get('geo15'))
            if r=='refresh':
                idx=torch.where(g['front_mask']&(g['front_gap']<=60),g['front_index']+1,0)
                idx=idx.masked_fill(g['lane_id']<0,-1)
                p=one(idx,x)
        active=valid.clone();active[:,0]=False
        z=readout(b['x'][:,10] if r=='flat' else x,p,r)
        u=torch.cat([h,z],-1);delta=self.res(u)
        if s!='off':
            gate=e[...,6]
            if s=='task':gate=gate*p[...,1]
            if s=='present':gate=gate*p[...,1:].sum(-1)
            if s=='local':gate=e[...,15]
            dv=e[...,2].clamp(-2,2)
            extra=dv.square() if s=='quad' else dv.abs() if s=='split' else dv*0
            phi=torch.stack([torch.ones_like(dv) if s=='mask' else dv,extra],-1)
            W=self.coef(torch.zeros_like(u) if s=='shared' else u).unflatten(-1,(2,2))
            delta=delta+gate[...,None]*(W*phi[...,None,:]).sum(-1)
        return delta*active[...,None]

def build(ref,surf,h,jerk=0.):
    if ref not in REF or surf not in SURF:raise ValueError((ref,surf))
    if surf=='task' and ref in ('base','coverage','type'):raise ValueError('task requires a pointer')
    net=WorldModel('v2d_refresh',h);net.probe15=Probe(h,ref,surf);net.jerk15=jerk
    return net

def prepare(net,raw):
    aux={k[2:]:v for k,v in raw.items() if k.startswith('q_')}
    b={k:v for k,v in raw.items() if not k.startswith('q_')}
    b['x']=b['x'][:,:31];b['valid']=b['valid'][:,:31]
    # Explicit allowlist: future outcomes and evaluation groups never reach a router.
    r=net.probe15.ref
    allow={'base':(), 'pin':('anchor',),'refresh':('anchor',),'online':('anchor',),
           'latent':('anchor','prior'),'wrong':('wrong',),'shuffle':('shuffle',)}.get(r,('target',))
    b['ref15'],logits=net.probe15.select(b['x'][:,10],b['valid'][:,10],{k:aux[k] for k in allow})
    return b,aux,logits

def auxiliary(logits,y):
    loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-1,reduction='sum')
    return loss/(y>=0).sum().clamp_min(1)
