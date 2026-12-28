"""Interventions on V22. All policy features come from the current public state."""
import torch
from torch import nn
from torch.nn import functional as F
from tf22.model import Study,build as parent
from tf21.model import event_targets
from tf21.marked import transition
from tf20.execution import surface
from taskflow.oracle15 import one,readout,relative
from taskflow.physics import step
from taskflow.episodes15 import candidates

def pair_values(x,b,valid):
    # Same CV and projected box convention as tf20.execution. Unit of pressure = 10 m.
    v=x[...,3]; h=x[...,2]; d=x[:,None,:,:2]-x[:,:,None,:2]
    t=torch.stack([h.cos(),h.sin()],-1)
    s=(d*t[:,:,None]).sum(-1)
    n=d[...,1]*t[:,:,None,0]-d[...,0]*t[:,:,None,1]
    c=h[:,None,:]-h[:,:,None];L,W=b['size'].unbind(-1)
    g=s-.5*(L[:,:,None]+L[:,None,:]*c.cos().abs()+W[:,None,:]*c.sin().abs())
    m=g-2-1.2*v[:,:,None];dv=v[:,None,:]*c.cos()-v[:,:,None]
    ok=(s>0)&(s<65)&(n.abs()<6)&(c.cos()>.5)&valid[:,None,:]&valid[:,:,None]
    return m,dv,ok,t

def phi(m):
    return ((-m).relu()/10).clamp_max(3)

def branch(net,h,x,b,valid,p):
    # Exact expectation of additive logits at ONE common state. Includes open.
    # No top-k and no gradient through support selection. Unknown (mass 0) uses z=0.
    m,dv,ok,_=pair_values(x,b,valid)
    cost=ok*.5*(phi(m+.5*dv)+phi(m+dv))
    rel=relative(x);zero=torch.zeros_like(rel[:,:,:1])
    z=torch.cat([zero,rel],2);lead=torch.cat([zero[...,:1],torch.ones_like(rel[...,:1])],2)
    z=torch.cat([torch.ones_like(lead),lead,z],-1)
    # Factor h out of the affine maps instead of materializing B*N*N*2H.
    def linear(l):
        return F.linear(h,l.weight[:,:-6],l.bias).unsqueeze(-2)+F.linear(z,l.weight[:,-6:])
    res=net.res[2](F.silu(linear(net.res[0])))
    k=linear(net.coef)[...,2]
    corr=-.35*torch.tanh(k*F.pad(cost,(1,0)))
    val=res+torch.stack([corr,corr*0],-1)
    empty=net.res(F.pad(h,(0,6)))
    return (p[...,None]*val).sum(-2)+(1-p.sum(-1,keepdim=True))*empty

def exposure(x,b,g,valid):
    m,dv,ok,t=pair_values(x,b,valid)
    e=x[:,0];y=e;impact=0.
    for dt in (.5,1.):
        y=step(y,e[...,4:6],dt=.5,substeps=4)
        ref=e[:,:2]+t[:,0]*e[:,3:4]*dt
        shift=((y[:,:2]-ref)[:,None]*t).sum(-1)
        base=m[...,0]+dt*dv[...,0]
        impact=impact+.5*(phi(base+shift)-phi(base))
    sp=((y[:,None,3]-e[:,None,3])/10).expand_as(impact)
    gate=ok[...,0]&g['front_mask']&(g['front_id']==b['ids'][:,0:1])&(g['lane_id']>=0)
    return sp,impact,gate

class Test(Study):
    def forward(self,h,x,valid,b,memory):
        t=memory['tick'];g=memory['geo15'][1];active=self.active(valid)
        if not t:
            self.traces=[];self.null21=[];self.shadow=[];self.rawopen=[]
            if getattr(self,'monitor20',False):self.stats23=[];self.trace22=[]
        idx=torch.where(g['front_mask']&(g['front_gap']<=60),g['front_index']+1,0)
        idx=idx.masked_fill(g['lane_id']<0,-1)
        old=b['ref15'];cur=one(idx,x)*active[...,None]
        arm=self.arm;test=self.test;zero=x[...,3]*0
        amp=zero;gate=zero;pressure=zero;raw=zero
        if self.ref=='dual':
            p=transition(self,x,b,valid,memory,old,t,'dual',h)
            prev=memory.get('prev23',idx);memory['prev23']=idx
            use=(idx==prev)&(idx>0)&(t>=1)&active&b['stable17']&(old.argmax(-1)>0)&(old.argmax(-1)!=idx)
            if test not in ('new','newNoMaint','newNoRel','both','newPulse','newLevel','newJoint','newNoPulse','newNoLevel','newNull','newOther'):
                use=torch.zeros_like(use)
            repl=cur
            if test=='newNull':repl=one(idx*0,x)
            if test=='newOther':
                ok,cost=candidates(x,valid)
                ok=ok&~cur[...,1:].bool()&~old[...,1:].bool()
                # Identity foil: where no second feasible option exists keep the same positive.
                alt=one(cost.masked_fill(~ok,1.e8).argmin(-1)+1,x)
                repl=torch.where(ok.any(-1)[...,None],alt,cur)
                pressure=(use&ok.any(-1)).float()
            if test=='pin':p=old
            pre=p;p=torch.where(use[...,None],repl,p)
            if getattr(self,'monitor20',False):self.trace22.append((use.float(),pre,p))
            z=readout(x,p,self.ref)
            if test in ('noRel','newNoRel'):z=F.pad(z[...,:2],(0,4))
            u=torch.cat([h,z],-1)
            d=self.res(u)
            add=surface(self,u,x,p,g,b,valid,zero,memory,'maint')
            if 'mute23' in b:
                assert not self.training
                add=add*(~(b['mute23']&(b['boundary23']<=t)))[...,None]
            if test not in ('noMaint','newNoMaint'):d=d+add
            if test in ('branch','both') and 'reset_uniform' not in b:
                # Stochastic paths use a single categorical draw as before.
                nxt=branch(self,h,x,b,valid,p)
                amp=(nxt-d).abs().sum(-1);d=nxt
            if arm=='release':
                # Factual open versus latent unknown: require a resolved lane and two ticks open.
                keep=(idx==0)&(prev==0)&(t>=1)&active&(old.argmax(-1)>0)&b['stable17']
                gate=keep.float()*p[...,0]
                v=x[...,3]
                a=torch.stack([torch.ones_like(v),v/20,x[...,4]/5],-1)
                amp=.25*torch.tanh(self.extra(a).squeeze(-1))*gate
                if test=='unweighted':amp=.25*torch.tanh(self.extra(a).squeeze(-1))*keep
                if test!='off':d=d+torch.stack([amp,zero],-1)
        else:
            d=super().forward(h,x,valid,b,memory)
            prev=memory.get('prev23',idx);memory['prev23']=idx
        if arm in ('pulse','level','jointAdapter','carry'):
            # Common frozen base. Pulses are predicted positive-to-positive switches only.
            w=torch.where((idx>0)&(prev>0)&(idx!=prev),torch.ones_like(zero),
                          .65*memory.get('pulse23',zero))*(idx>0)
            memory['pulse23']=w
            gap=(g['front_gap']-2-1.2*x[...,3])/10
            z=torch.stack([torch.ones_like(gap),gap.clamp(-3,3),(g['front_dv']/10).clamp(-3,3)],-1)
            a=.25*torch.tanh(self.extra(z))
            level=a[...,0]*(idx>0);pulse=a[...,-1]*w
            if arm=='carry':
                # Continuous correction follows the active relation, transferable only to another positive.
                last=memory.get('inertia',zero)
                transfer=(prev>0)&(idx>0)
                if test=='reset' or (arm=='carry' and getattr(self,'reset23',False)):transfer=transfer&(prev==idx)
                level=.35*level+.65*last*transfer
                memory['inertia']=level
            gate=w
            if arm in ('level','jointAdapter','carry') and test!='newNoLevel':amp=amp+level
            if arm in ('pulse','jointAdapter') and test!='newNoPulse':amp=amp+pulse
            if test!='off':d=d+torch.stack([amp,zero],-1)
        if arm in ('speed','impact','support'):
            sp,imp,gate=exposure(x,b,g,valid)
            pressure=imp.abs()*gate;physical_imp=imp
            if getattr(self,'monitor20',False) and not t:self.exp23=[]
            if arm=='speed' or test=='drop':imp=zero
            if arm=='support':imp=sp*(imp.abs()>0)
            if test=='reverse':imp=-imp
            # shared response to speed; second coordinate is variation in constraint cost.
            amp0=self.extra(torch.stack([sp,imp],-1)).squeeze(-1)*gate
            delayed=gate*memory.get('past',zero)
            raw=.3*amp0+.7*delayed
            memory['past']=raw
            amp=.35*torch.tanh((delayed if test=='lag' else raw)/.35)
            if getattr(self,'monitor20',False):
                self.exp23.append((gate&(physical_imp>0),gate&(physical_imp<0),gate&(physical_imp==0),amp if test!='off' else zero))
            if test!='off':d=d+torch.stack([amp,zero],-1)
        if getattr(self,'monitor20',False):self.stats23.append((gate.float(),amp.abs(),pressure,amp))
        return d*active[...,None]

def build(a,arm,weights=None):
    m=parent(a.ref,a.surface,a.hidden,a.jerk)
    if weights is not None:m.load_state_dict(weights)
    if a.ref in ('dual','refresh'):
        with torch.random.fork_rng(devices=[]):
            p=Test(a.hidden,a.ref,a.surface)
            p.load_state_dict(m.probe15.state_dict())
            p.arm=arm;p.test='normal'
            m.probe15=p
            if arm in ('speed','impact','support','level','pulse','jointAdapter','carry','release'):
                m.requires_grad_(False)
                p.extra=nn.Linear(2 if arm in ('speed','impact','support') else 3,2 if arm=='jointAdapter' else 1,bias=False)
                nn.init.zeros_(p.extra.weight)
            if arm in ('joint','cut','modular'):
                def rate_hook(mod,args,y):
                    if not p.training:return
                    # Local copy has the same scalar score, with the auxiliary input detached.
                    p.shadow.append(mod[2](mod[1](mod[0](args[0].detach()))).squeeze(-1))
                    if arm=='modular':return y.detach()
                def open_hook(mod,args,y):
                    if not p.training:return
                    p.rawopen.append(y.squeeze(-1))
                    if arm=='modular':return y.detach()
                p.rate.register_forward_hook(rate_hook)
                p.open21.register_forward_hook(open_hook)
    elif a.ref=='base':
        m.probe15.test='normal'
        def mask(mod,args):
            v=args[0];test=m.probe15.test
            if test=='normal':return
            z=v.clone();i=a.hidden+32
            if test in ('dropTask','dropBoth'):z[...,i:]=0.
            if test in ('dropGeo','dropBoth'):z[...,i-16:i]=0.
            if test=='dropYaw':z[...,i+7]=0.
            return (z,)
        m.context.register_forward_pre_hook(mask)
    return m

def objectives(p,q,b):
    if not p.traces:return None
    y,risk,_=event_targets(q,b,len(p.traces));hit=y&risk
    z=torch.stack(p.traces if p.arm=='joint' else p.shadow,1)
    l=torch.stack(p.rawopen,1)
    allowed=b['stable17']&(b['ref15'][...,1:].sum(-1)>0)
    ok=allowed[:,None]&(torch.arange(1,1+len(p.traces),device=z.device)[None,:,None]>=3)
    z=z.masked_fill(~ok,-50.)
    def loss(v,t,m):return (F.binary_cross_entropy_with_logits(v,t.float(),reduction='none')*m).sum()/m.sum().clamp_min(1)
    return loss(z,y,risk),loss(l,q['series'][:,11:11+len(p.traces)]==0,hit)
