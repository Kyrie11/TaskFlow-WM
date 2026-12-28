"""Longitudinal-only research replacement for the additive V23 probe.
The lateral channel and the proposing event model remain frozen. This is NOT an ego planner.
"""
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F
from taskflow.model import WorldModel
from taskflow.oracle15 import one
from taskflow.episodes15 import candidates
from tf23.model import build as previous, pair_values

def classifier(a,arm):
    # Recreate the exact 23 training stream. Only the auxiliary BCE sees the live features.
    net=previous(a,'joint' if arm in ('bothBack','joint') else 'cut')
    p=net.probe15
    if arm in ('openBack','bothBack'):
        def remember(module,args):
            if p.training:p.bce_input24=args[0]
        def local(module,args,out):
            if p.training:
                # registered after V23's hook; same logits, parameter and input gradient
                p.rawopen[-1]=module[2](module[1](module[0](p.bce_input24))).squeeze(-1)
                del p.bce_input24
        p.rate.register_forward_pre_hook(remember)
        p.open21.register_forward_hook(local)
    return net

def hist(x,b):
    # No current resource or future observation. Current filtered speed, acceleration
    # and causal evidence on the same vehicle are the only inputs at initialization.
    past=b['x'][:,0:11,:,3];ok=b['valid'][:,0:11]
    v=x[...,3]
    dv=(past[:,1:]-past[:,:-1])*(ok[:,1:]&ok[:,:-1])
    return torch.stack([v/20,x[...,4]/4,dv[:,-3:].sum(1),dv.sum(1)/3,
                        dv.abs().mean(1),ok.float().mean(1)],-1)

class Follow(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.predict=nn.Sequential(nn.Linear(6,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,6))
        self.policy=nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,2))
        self.adapt=nn.Linear(3,1,bias=False)
        self.response=nn.Linear(2,1,bias=False)
        nn.init.zeros_(self.response.weight);nn.init.zeros_(self.adapt.weight)
        nn.init.zeros_(self.predict[-1].bias)
        with torch.no_grad():self.predict[-1].weight.mul_(.1)
        self.test='normal'
    def forward(self,x,valid,b,mem,posterior):
        arm,test=self.arm,self.test
        g=mem['geo15'][1];t=mem['tick'];v=x[...,3];a=x[...,4];zero=v*0
        if t==0:
            z=self.predict(hist(x,b))
            offset=4*z[...,0].tanh()
            mem['plan24']=((v+offset).clamp(0,35),offset,.65+1.1*z[...,1].sigmoid(),
                .1+.9*z[...,2].sigmoid(),.05+.6*z[...,3].sigmoid(),
                .04+.75*z[...,4].sigmoid(),z[...,5])
        vf,offset,T,kv,kd,kp,base_log=mem['plan24']
        if arm in ('instant','reactive') or test=='recenter':vf=(v+offset).clamp(0,35)
        if test=='noGoal':vf=v
        if test=='fixedT':T=1.2+zero
        idx=torch.where(g['front_mask']&(g['front_gap']<=60),g['front_index']+1,0)
        idx=idx.masked_fill(g['lane_id']<0,-1)
        prev=mem.get('id24',idx)
        change=(idx>0)&(prev>0)&(prev!=idx)
        pulse=torch.where(change,torch.ones_like(v),.65*mem.get('pulse24',zero))*(idx>0)
        mem.update(id24=idx,pulse24=pulse)
        cur=one(idx,x)
        target=cur
        stable=b['stable17']&(b['ref15'][...,1:].sum(-1)>0)
        if (arm=='event' and test!='noEvent') or test=='posterior':
            # Event prior gets up to 25% mass under a valid observed geometry;
            # missing observations are handled by decaying force, not a spurious open ID.
            w=(stable&(idx>=0)).float()*(1. if test=='posterior' else .25)
            target=(1-w[...,None])*cur+w[...,None]*posterior
        if test=='pin':target=b['ref15']
        if test=='empty':target=one(idx*0,x)
        if test=='alternate':
            ok,cost=candidates(x,valid)
            ok=ok&~cur[...,1:].bool()&~b['ref15'][...,1:].bool()
            use=(idx>0)&(b['ref15'].argmax(-1)!=idx)&ok.any(-1)&stable
            alt=one(cost.masked_fill(~ok,1.e8).argmin(-1)+1,x)
            target=torch.where(use[...,None],alt,target)
        m0,dv,ok,_=pair_values(x,b,valid)
        gap=m0+2+1.2*v[...,None]
        wt=target[...,1:]*ok
        valid_mass=wt.sum(-1)
        m=gap-2-T[...,None]*v[...,None]
        # Alternative inputs to the SAME-capacity observer. No unbound pair can be read.
        if arm in ('raw','reactive'):
            features=torch.stack([gap/30,dv/10,(v[...,None]/20).expand_as(gap)],-1)
        else:
            features=torch.stack([m/15,dv/10,(m+dv)/15],-1)
        z=self.policy(features.clamp(-3,3))
        gain=.15+1.7*z[...,0].sigmoid()
        # Positive brake demand, normalized by 10 m, with smooth onset.
        def soft(r):return F.softplus(-r/2)*.2
        cost=.5*(soft(m+.5*dv)+soft(m+dv))
        if arm in ('raw','reactive'):cost=F.softplus(z[...,1])*.4
        else:cost=cost*(.75+.5*z[...,1].sigmoid())
        pressure=(wt*cost*gain).sum(-1)
        f=kp*pressure
        lagged=mem.get('brake24',f)
        keep=arm in ('bridge','event','speed24','expo24','active24') and test!='noMemory'
        # Stronger restrictions act now. Only the release of brake demand is filtered.
        brake=f+.6*torch.relu(lagged-f) if keep else f
        mem['brake24']=brake
        act=kv*(vf-v)-kd*a
        # Only valid selected pairs can trigger boundary feedback.
        znew=torch.stack([valid_mass,(m.clamp(-30,30)*wt).sum(-1)/10,
                           (dv.clamp(-30,30)*wt).sum(-1)/10],-1)
        transient=zero
        if arm in ('bridge','event','speed24','expo24','active24') and test!='noPulse':
            transient=.25*torch.tanh(self.adapt(znew).squeeze(-1))*pulse
        inc=zero;impact=zero
        if arm in ('speed24','expo24','active24'):
            rec=ok[...,0]&(idx==1)
            # Same predicted headway as the consuming predicate, fixed for both forecasts.
            from taskflow.physics import step
            e=x[:,0];y=e;impact=zero;h=x[...,2];u=torch.stack([h.cos(),h.sin()],-1)
            for dt in (.5,1.):
                y=step(y,e[...,4:6],dt=.5,substeps=4)
                shift=((y[:,:2]-e[:,:2]-dt*u[:,0]*e[:,3:4])[:,None]*u).sum(-1)
                r=m[...,0]+dt*dv[...,0]
                impact=impact+.5*(soft(r+shift)-soft(r))
            sp=((y[:,None,3]-e[:,None,3])/10).expand_as(v)
            term=impact if arm=='expo24' else sp*(impact.abs()>1.e-3) if arm=='active24' else zero
            if test=='noImpact':term=zero
            if test=='flip':term=-term
            impulse=self.response(torch.stack([sp,term],-1)).squeeze(-1)
            last=mem.get('r24',zero)
            val=rec*(.3*impulse+.7*last)
            mem['r24']=val
            inc=.35*torch.tanh((rec*last if test=='delay' else val)/.35)
            if test=='noResponse':inc=zero
            impact=impact*rec
        # The only mean path. No full-context additive head and no angle features.
        mu=act-brake+transient+inc
        scale=base_log-1.0
        if test in ('fixedScale','varyingScale'):
            # Training-fold calibration only. Nothing from the realized future enters the state.
            w=self.calibration[test]
            change=(pulse+torch.abs(brake-lagged)+(idx<0).float()).clamp(0,1)
            vol=mem.get('vol24',zero)
            mem['vol24']=.75*vol+.25*(a-mem.get('a24',a)).abs()
            mem['a24']=a
            scale=scale+1.2*torch.tanh(w[0]+w[1]*change+w[2]*vol)

        # Same-state, same-history interventions. Change only THIS longitudinal action.
        # The output is in physical acceleration units (after decoding). No reference
        # to the next recorded target. Holding pulse fixed isolates pressure mediation.
        diag=()
        if mem.get("monitor24",False):
            from taskflow.physics import bounds
            lo,hi=bounds(x)
            span=.5*(hi[...,0]-lo[...,0])
            diff=lambda other:span*(mu.tanh()-other.tanh())
            def smooth(q):return q+.6*torch.relu(lagged-q) if keep else q
            fresh=kp*(cur[...,1:]*ok*cost*gain).sum(-1)
            # Replace only the value of the maintained free-speed reference.
            dvgoal=diff(mu-kv*(vf-(v+offset).clamp(0,35)))
            diag=(vf,vf-v,T,valid_mass,pressure,brake,brake-f,transient,impact,inc,mu,scale,act,
                  dvgoal,diff(mu+brake-smooth(zero)),diff(mu+brake-smooth(fresh)),
                  diff(mu-transient),diff(mu-inc),diff(mu+brake-f),
                  (idx<0).to(v),(idx==0).to(v),(change).to(v))

        return mu,scale.clamp(-3,1),target,diag

FIELDS='target_v speed_error headway valid_mass pressure brake release_tail pulse_logit expo response_logit mu24 scale24 free_logit da_goal da_pressure da_vs_fresh da_pulse da_response da_tail unknown resolved_empty positive_change'.split()
def decide(self,x,mask,b,h,anchor=None,prepared=None,memory=None):
    # Keep the frozen lateral policy and the event posterior. Discard BOTH original
    # longitudinal outputs. No teacher forcing of future observations.
    with torch.no_grad():
        oldmu,oldscale,h=WorldModel.decide(self,x,mask,b,h,anchor,prepared,memory)
    p=self.probe15
    initial=b['ref15']
    if memory['tick']==0:
        post=initial
        if getattr(p,'monitor20',False):self.track24=[]
    elif 'reset_uniform' in b:post=memory['p17']
    else:post=memory['surv17'][...,None]*initial+memory['mix17']
    memory['monitor24']=getattr(p,'monitor20',False)
    mu,log,target,diag=self.follow24(x,mask,b,memory,post.detach())
    if getattr(p,'monitor20',False):
        self.track24.append(diag)
        p.trace22[-1]=((target-post).abs().sum(-1)*.5,post,target)
    return torch.stack([mu,oldmu[...,1]],-1),torch.stack([log,oldscale[...,1]],-1),h

def build(a,arm,w):
    m=previous(a,'dual',w);m.requires_grad_(False)
    m.follow24=Follow(arm)
    m.decide=MethodType(decide,m)
    return m
