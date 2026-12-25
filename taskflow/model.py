import torch
from torch import nn
from .features import features,DIM
from .physics import decode,inverse_target,step,wrap,bounds

class WorldModel(nn.Module):
    def __init__(self,mode='relative',hidden=96):
        super().__init__(); self.mode=mode;self.hidden=hidden
        self.updated=mode.startswith(('v11_','v12_','v13_','v2a_','v2b_','v2c_')); self.task=mode.startswith(('v2a_','v2b_','v2c_')); self.task_bounds= self.task and not mode.startswith(('v2b_feature_','v2c_feature_'))
        self.v14=mode.startswith(('v14_','v2d_'))
        self.updated=self.updated or self.v14
        self.task=self.task or mode.startswith('v2d_')
        self.variant=mode.removeprefix('v14_')
        self.surface=self.variant in ('surface_off','linear','quadratic','shared','context','front_linear','front_lag3','front_avg','front_mix')
        self.hist=nn.Sequential(nn.Linear(11,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.gru=nn.GRUCell(hidden,hidden)
        self.context=nn.Sequential(nn.Linear(DIM+hidden,hidden),nn.SiLU(),nn.LayerNorm(hidden))
        self.attn=nn.MultiheadAttention(hidden,4,batch_first=True)
        self.head=nn.Sequential(nn.Linear(hidden*2,hidden),nn.SiLU(),nn.Linear(hidden,4))
        # Four extra coefficients, shared between recipients. Zero init
        # preserves the initial model and the RNG stream for matched seeds.
        if mode=='v13_residual':self.raw_R=nn.Parameter(torch.zeros(2,2))
        if self.surface:
            self.coef=nn.Linear(hidden*2,32)
            nn.init.zeros_(self.coef.weight)
            nn.init.zeros_(self.coef.bias)
        if self.variant=='front_mix':
            with torch.random.fork_rng(devices=[]):
                self.mix=nn.Linear(hidden*2,4)
            nn.init.zeros_(self.mix.weight);nn.init.zeros_(self.mix.bias)
    def update(self,x,mask,b,h):
        ego=torch.zeros_like(mask,dtype=x.dtype);ego[:,0]=1
        pos=x[...,:2]; yaw=x[...,2:3]
        if self.updated and self.mode!='v11_global':
            e=x[:,0:1,2];d=pos-x[:,0:1,:2];pos=torch.stack((d[...,0]*e.cos()+d[...,1]*e.sin(),-d[...,0]*e.sin()+d[...,1]*e.cos()),-1);yaw=wrap(yaw-x[:,0:1,2:3])
        z=torch.cat((pos/50,yaw.sin(),yaw.cos(),x[...,3:4]/30,
                     x[...,4:5]/5,x[...,5:6]/.22,b['size']/5,ego[...,None],mask[...,None]),-1)
        z=self.hist(z)*mask[...,None]
        hnew=self.gru(z.flatten(0,1),h.flatten(0,1)).reshape_as(h)
        return torch.where(mask[...,None],hnew,h)
    def init(self,b,start):
        x=b['x'];h=x.new_zeros((*x.shape[0:1],x.shape[2],self.hidden))
        for t in range(max(0,start-10),start):
            h=self.update(x[:,t],b['valid'][:,t],b,h)
        return h
    def decide(self,x,mask,b,h,anchor=None,prepared=None,memory=None):
        h=self.update(x,mask,b,h)
        kind=getattr(self,"delivery_override",self.variant)
        local=kind in ('local','front','reverse','permuted')
        if memory is not None and 'geo15' in memory:
            from .features_v11 import context
            f=context(x,mask,b,'v11_resource',cache15=memory['geo15'])
        elif local or self.surface or kind=='broadcast':
            from .v14 import local_features,basis
            f=local_features(x,mask,b,kind)
        else:
            f=features(x,mask,b,'v11_resource' if self.v14 else self.mode)
        if self.task:
            from .binding import anchored
            ftask=(anchored(x,mask,b,anchor) if prepared is None else prepared)[0]
            if self.mode in ('v2d_geometry','v2d_nominal'):
                keep=torch.zeros_like(ftask);keep[...,10:12]=1
                ftask=ftask*(keep if self.mode=='v2d_nominal' else 1-keep)
            f=torch.cat((f[...,:32],ftask.clamp(-5,5)),-1)
        if local or self.surface:
            # Explicit delivery only through own readout. Public base features
            # and recurrent states still communicate motion through attention.
            e=f[...,32:]; masks=torch.zeros_like(e)
            if self.surface:masks[...,[6,7,13,15]]=e[...,[6,7,13,15]]
            base=torch.cat((f[...,:32],masks),-1)
            z0=self.context(torch.cat((h,base),-1))
            z=self.context(torch.cat((h,f),-1)) if local else z0
        else:
            z0=z=self.context(torch.cat((h,f),-1))
        a,_=self.attn(z0,z0,z0,key_padding_mask=~mask,need_weights=False)
        inputs=torch.cat((z,a),-1)
        out=self.head(inputs)
        mu=out[...,:2]
        if hasattr(self,"probe15"):mu=mu+self.probe15(inputs,x,mask,b,memory)
        if self.surface:
            W=self.coef(torch.zeros_like(inputs) if kind=='shared' else inputs).unflatten(-1,(2,16))
            phi=basis(e,kind)
            if kind=='context':
                # Same dynamic coefficient count, replacing delta by static/kinematic context.
                phi=torch.cat((base[...,:12],torch.zeros_like(e[...,12:])),dim=-1)*e[...,15:]
            if kind=='front_linear':phi=phi*e[...,6:7]
            if kind in ('front_lag3','front_avg','front_mix'):
                from .v14 import lag_features
                if memory is None:memory=dict(valid=mask,queue=[])
                taps=lag_features(phi,e,x,b,memory)
                if kind=='front_lag3':phi=taps[...,2,:]
                elif kind=='front_avg':phi=taps.mean(-2)
                else:phi=(taps*self.mix(inputs).softmax(-1)[...,None]).sum(-2)
            extra=(W*phi[...,None,:]).sum(-1)
            # Fixed-weight stress controls, disabled in training and normal rollout.
            if getattr(self,'stress_control',None)=='gain':extra=extra*(2./3.)
            if getattr(self,'stress_control',None)=='burnin' and memory['tick']<3:extra=extra*0
            mu=mu+extra
        if self.mode=='v13_residual':
            applied=x[:,0,4:6]/x.new_tensor([5.,.22])
            # Last slot is public V11 role-or-near gate, with ego cleared.
            mu=mu+f[...,-1:]*(applied@self.raw_R.T)[:,None,:]
        return mu,out[...,2:].clamp(-3,1),h

def rollout(model,b,start,steps,noise=None,ego_actions=None,freeze=None,replay_ego=False,task_anchor=None,nominal_only=False):
    x=b['x'][:,start]; mask=b['valid'][:,start]; h=model.init(b,start)
    from .v14 import initial
    x=initial(b,start,model.mode)
    if not mask[:,0].all():raise ValueError('Ego must be valid at rollout start')
    ys=[]; us=[]; mus=[]; logs=[]; xs=[]; los=[]; his=[]; bind=[]
    anchor=None
    # Reuse geometry only when the binding is exactly the fresh argmin at
    # this same tick. Never cache across ticks, pinned bindings or task resets.
    fast15=hasattr(model,'probe15') and model.mode=='v2d_refresh' and task_anchor is None and getattr(model,'cache15',True)
    if fast15:from .features_v11 import geometry
    if model.task:
        from .binding import birth,anchored,refresh_values
        anchor=(None if fast15 else birth(x,mask,b)) if task_anchor is None else task_anchor
        initial_anchor=anchor
    if ego_actions is None:
        # Per-interval independent replay proxies. Only the integrator below
        # can access them; future entries never enter the policy.
        _,ego_actions,_,_=inverse_target(b['x'][:,start:start+steps,0],b['x'][:,start+1:start+steps+1,0])
    memory=dict(valid=mask,queue=[])
    for j in range(steps):
        memory['tick']=j
        xs.append(x)
        prepared=None
        if model.task:
            if fast15:
                memory['geo15']=geometry(x,mask,b)
                anchor=birth(x,mask,b,cache15=memory['geo15'])
            elif model.mode in ('v2a_refresh','v2b_feature_refresh','v2d_refresh','v2d_geometry','v2d_nominal','v2d_speed'):
                if j or task_anchor is not None:anchor=birth(x,mask,b)
                if model.mode=='v2d_speed':anchor=dict(anchor,speed=initial_anchor['speed'])
            elif model.mode in ('v2b_bind_only','v2c_feature_bind_only','v2d_bind'):
                anchor=refresh_values(x,mask,b,anchor)
            elif model.mode in ('v2b_anchor_only','v2c_feature_anchor_only','v2d_anchor'):
                if j or task_anchor is not None:
                    fresh=birth(x,mask,b)
                    anchor=dict(anchor,lane=fresh['lane'],front=fresh['front'])
            prepared=anchored(x,mask,b,anchor,cache15=memory.get("geo15"))
        mu,log,h=model.decide(x,mask,b,h,anchor,prepared,memory)
        z=mu if noise is None else mu+log.exp()*noise[:,j]
        lo,hi=bounds(x)
        if model.task:
            _,tlo,thi,diag=prepared;bind.append(diag)
            if model.task_bounds:lo,hi=tlo,thi
        u=lo+(hi-lo)*(.5+.5*z.tanh());los.append(lo);his.append(hi)
        if nominal_only:
            if not model.task:raise ValueError("Nominal controller requires V2a")
            u=diag["nominal"]
        if freeze is not None:u=torch.cat((u[:,:1],freeze[:,j,1:]),1)
        eu=ego_actions[:,j]
        u=torch.cat((eu[:,None],u[:,1:]),1)
        y=step(x,u)
        if replay_ego:y=torch.cat((b['x'][:,start+j+1,:1],y[:,1:]),1)
        y=torch.where(mask[...,None],y,x)
        ys.append(y);us.append(u);mus.append(mu);logs.append(log)
        x=y
    return dict(x=torch.stack(ys,1),u=torch.stack(us,1),mu=torch.stack(mus,1),log=torch.stack(logs,1),pre=torch.stack(xs,1),lo=torch.stack(los,1),hi=torch.stack(his,1),binding=bind)

def train_loss(model,b,start,steps,objective="auto"):
    if (model.mode=='v13_velocity_init' or model.v14) and objective=='auto':objective='measurement'
    if (model.mode=='v13_velocity_init' or model.v14) and objective!='measurement':
        raise ValueError('Use measurement objective for filtered initial state')
    if model.mode=='v13_residual' and objective=='legacy':
        raise ValueError("Use robust or measurement for the residual diagnostic")
    if objective=="measurement":return robust_loss(model,b,start,steps,proxy_weight=0.)
    if objective=="robust" or (objective=="auto" and model.updated):return robust_loss(model,b,start,steps)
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


def robust_loss(model,b,start,steps,proxy_weight=.15):
    """Censored proxy labels are not treated as exact Gaussian targets.
    Reliable single-tick proxy supervision + rollout measurement loss.
    Stochastic variance receives a proper univariate energy-score term on
    one-step velocity/yaw. No claim of full trajectory likelihood.
    """
    r=rollout(model,b,start,steps); y=b['x'][:,start+1:start+steps+1];x=b['x'][:,start:start+steps]
    m=b['valid'][:,start,None]&b['valid'][:,start+1:start+steps+1]&b['valid'][:,start:start+steps];m=m.clone();m[:,:,0]=False
    denom=m.sum().clamp_min(1);_,u,clip,km=inverse_target(r['pre'][:,0],y[:,0]);lo=r['lo'][:,0];hi=r['hi'][:,0]
    # Original inverse residual, plus residual caused by the task controller's smaller control support.
    feasible=(u>lo+1e-4)&(u<hi-1e-4)&(hi-lo>1e-5)
    reliable=torch.stack((m[:,0],m[:,0]&km),-1)&(clip<x.new_tensor([.25,.005]))&feasible
    z=torch.atanh((2*(u-lo)/(hi-lo).clamp_min(1e-6)-1).clamp(-.98,.98))
    mu,log=r['mu'][:,0],r['log'][:,0]; nll=(.5*((z-mu)*(-log).exp()).square()+log)
    nll=(nll*reliable).sum()/reliable.sum().clamp_min(1)
    pred=r['x']; e=(pred[...,:2]-y[...,:2]).square().sum(-1).clamp_min(1e-8).sqrt();v=(pred[...,3]-y[...,3]).abs();ang=wrap(pred[...,2]-y[...,2]).abs()
    motion=((torch.nn.functional.smooth_l1_loss(e,torch.zeros_like(e),reduction='none')+.3*v+.2*ang)*m).sum()/denom
    # Keep the same unmasked validation motion metric for checkpoint choice.
    heading_ok=(.5*(x[...,3]+y[...,3])>=1.) if model.mode=='v14_slow_mask' else None
    if heading_ok is not None:
        surrogate=((torch.nn.functional.smooth_l1_loss(e,torch.zeros_like(e),reduction='none')+.3*v+.2*ang*heading_ok)*m).sum()/denom
    else:surrogate=motion
    # Two samples, independent noises; only measured first transition, including stopped agents.
    def sample():
        q=mu+log.exp()*torch.randn_like(mu);return step(r['pre'][:,0],lo+(hi-lo)*(.5+.5*q.tanh()))
    s1,s2=sample(),sample();target=y[:,0]
    dist=lambda a,b:(a[...,3]-b[...,3]).abs()+.5*wrap(a[...,2]-b[...,2]).abs()
    if heading_ok is not None:
        dist=lambda a,b:(a[...,3]-b[...,3]).abs()+.5*heading_ok[:,0]*wrap(a[...,2]-b[...,2]).abs()
    score=(.5*(dist(s1,target)+dist(s2,target))-.5*dist(s1,s2))
    score=(score*m[:,0]).sum()/m[:,0].sum().clamp_min(1)
    loss=proxy_weight*nll+surrogate+.5*score
    if model.mode=='v13_residual':loss=loss+.01*model.raw_R.square().sum()
    if model.mode=='v14_smooth' or getattr(model,'jerk15',0.):
        # Dimensionless jerk penalty, fixed scale of 10 m/s^3.
        loss=loss+getattr(model,"jerk15",.02)*((pred[...,4]-r['pre'][...,4]).square()*m).sum()/denom
    # Materialize all metrics together so CUDA transfers one small tensor.
    obs=torch.stack((m[:,0],m[:,0]&km),-1)
    total=obs.sum().clamp_min(1)
    stats=torch.stack((loss.detach(),nll.detach(),motion.detach(),(clip*obs).sum()/total,
                       denom.to(loss.dtype),reliable.sum()/total,score.detach())).tolist()
    stats[4]=int(stats[4])
    return loss,dict(zip(('loss','proxy_nll','motion','projection_error','count',
                          'reliable_proxy_fraction','measurement_score'),stats))
