"""Controlled probes on the unchanged v15 integrator. Future codes only enter losses, evaluation, or explicitly privileged arms."""
import torch
from torch import nn
from taskflow.oracle15 import Probe,one,readout,relative
from taskflow.episodes15 import candidates
from taskflow.features_v11 import context
from taskflow.model import WorldModel
from taskflow.v14 import initial

from tf20 import fast,aligned,predicate,execution
from . import marked
MARKED=('dual','forced')+aligned.NEW+('mark','near','uniform','clock','teacher')
EVENTS=('pre','post')+MARKED
PRIV=aligned.PRIV18+('oracle','wrong','type','flat','coverage','perm')
REF=aligned.PREF+('base','direct','online','history','unsup','pin','refresh','hold','fixed','bounded','latent','half','freeid','bridge')+PRIV+EVENTS
SURF=('nom','rest')+execution.NAMES+predicate.NAMES+('gain','idmem','anymem','plainmem','long','instant','tasklong','delay','off','linear','task','present','half','mem','joint','zone','zmask','zreverse')

def hist_features(b):
    x=b['x'];mask=b['valid']
    ok=mask[:,6:11].all(1)
    d=relative(x[:,10])-relative(x[:,6])
    good=(ok[:,:,None]&ok[:,None,:])[...,None]
    return torch.cat([d*good,good.to(d)],-1)

class Probe16(Probe):
    def __init__(self,h,ref,surf):
        super().__init__(h,ref,surf)
        self.history=nn.Sequential(nn.Linear(13,32),nn.SiLU(),nn.Linear(32,1))
        self.rate=nn.Sequential(nn.Linear(2*h+6+1,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.constant_(self.rate[-1].bias,-5.)
        self.traces=[]
        with torch.random.fork_rng(devices=[]):
            self.mark,self.hazard=marked.heads()
            self.open21=nn.Sequential(nn.Linear(2*h+7,32),nn.SiLU(),nn.Linear(32,1))
            self.goal=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1))
            nn.init.zeros_(self.goal[-1].weight);nn.init.zeros_(self.goal[-1].bias)
    def start(self,b,aux):
        x=b['x'][:,10];m=b['valid'][:,10];r=self.ref
        # No evaluation fields in b. Post-window labels are explicitly privileged.
        if r in ('history','unsup'):
            ok,_=candidates(x,m)
            a=aux['anchor']
            hist=torch.stack([x[...,3]/20,x[...,4]/5,a.gt(0).float()],-1)
            z=torch.cat([relative(x),hist[:,:,None].expand(-1,-1,x.size(1),-1),
                         one(a,x)[...,1:,None],hist_features(b)],-1)
            logits=torch.cat([self.null(hist),self.history(z).squeeze(-1).masked_fill(~ok,-1e4)],-1)
            p=logits.softmax(-1)
        elif r=='perm':
            p=one(aux['perm'],x);logits=None
        elif r in EVENTS+aligned.PRIV18+aligned.PREF or r in ('hold','fixed','bounded','half','freeid','direct'):
            p=one(aux['anchor'],x);logits=None
            if r=='direct':p=p*0
            if r in ('half','freeid'):
                mass=(torch.full_like(x[...,3],.5) if r=='half' else aux['freeprior'])*aux['anchor'].gt(0)
                p=torch.cat([(1-mass[...,None])*aux['anchor'].ge(0)[...,None],mass[...,None]*p[...,1:]],-1)
        elif r=='bridge':
            p=one(aux['anchor'],x);logits=None
        else:
            keep={'anchor':aux['anchor']}
            if r=='latent':keep['prior']=aux['prior']
            if r in PRIV:keep.update({k:aux[k] for k in ('target','wrong')})
            p,logits=self.select(x,m,keep)
        active=m.clone();active[:,0]=False
        return p*active[...,None],logits

    def forward(self,h,x,valid,b,memory):
        p=b['ref15'];r=self.ref;s=self.surf.removesuffix('75')
        tick=memory['tick']
        if not tick:self.traces=[];self.null21=[]
        if s in ('nom','rest'):s='off'
        if 'geo15' in memory:g=memory['geo15'][1]
        else:
            from taskflow.features_v11 import geometry
            g=geometry(x,valid,b)[1]
        idx=torch.where(g['front_mask']&(g['front_gap']<=60),g['front_index']+1,0)
        idx=idx.masked_fill(g['lane_id']<0,-1)
        cur=one(idx,x)
        active=valid.clone();active[:,0]=False
        cur=cur*active[...,None]
        front=((g['front_id']==b['ids'][:,0:1])&g['front_mask']).float()
        dv=fast.follow(x,front) if s not in execution.NAMES+('off','gap') and not s.startswith('z') else torch.zeros_like(front)
        if r=='refresh':p=cur
        if r=='bridge':
            # Keep a plausible last ID only for <= 2 missing/open ticks.
            # Any resolved positive immediately supersedes the old relation.
            prev=memory.get('id21',b['ref15'])
            feasible,_=candidates(x,valid)
            plausible=((prev[...,1:]>0)&feasible).any(-1)
            age=memory.get('age21',torch.zeros_like(idx))
            keep=(idx<=0)&plausible&(age<2)
            p=torch.where(keep[...,None],prev,cur)
            memory.update(id21=p,age21=torch.where(keep,age+1,0))
        if r=='hold':
            prev=memory.get('prev16',idx)
            count=torch.where((idx==prev)&(idx>=0),memory.get('count16',torch.zeros_like(idx))+1,torch.zeros_like(idx)+(idx>=0).long())
            p=torch.where((count>=3)[...,None],cur,memory.get('held16',p))
            memory.update(prev16=idx,count16=count,held16=p)
        if r in aligned.PRIV18:
            p=torch.where((tick>=b['at18'])[...,None],one(b['dest18'],x),p)
        if r in MARKED:p=marked.transition(self,x,b,valid,memory,p,tick,r,h)
        if r in ('pre','post'):
            # First reset only. The prior tick has already been integrated at this call.
            z0=readout(x,p,r)
            inp=torch.cat([h,z0,(front*dv if s=='joint' else dv*0)[...,None]],-1)
            if tick:
                logit=self.rate(memory['pre16'] if r=='pre' else inp).squeeze(-1)
                # A three-frame confirmation cannot occur on the first two boundaries.
                allowed=(b['ref15'][...,1:].sum(-1)>0)&(tick>=3)
                logit=torch.where(allowed,logit,torch.full_like(logit,-50.))
                self.traces.append(logit)
                surv=memory.get('survival16',torch.ones_like(dv))*torch.sigmoid(-logit)
                memory['survival16']=surv
                if 'reset_uniform' in b:
                    # Discrete Monte Carlo evaluation of a first reset, with common random numbers.
                    surv=(b['reset_uniform']<surv).to(x)
                    self.traces[-1]=1-surv
                p=p*surv[...,None]+cur*(1-surv[...,None])
            memory['pre16']=inp
        if r=='flat':
            if not tick:memory['x016']=x
            z=readout(memory['x016'],p,r)
        else:z=readout(x,p,r)
        if r in aligned.PREF:z=aligned.preference(self,r,x,memory,tick,z)
        if r in ('fixed','bounded'):
            # Replace the constant mass feature for both arms by a speed error.
            if not tick:memory['speed16']=x[...,3]
            diff=memory['speed16']-x[...,3]
            if r=='bounded':diff=diff+2*torch.tanh(-diff/2)
            z=torch.cat([diff[...,None]/10,z[...,1:]],-1)
        if s in predicate.NAMES:
            z,slack,closing=predicate.features(x,p,b)
        u=torch.cat([h,z],-1);delta=self.res(u)
        if s in predicate.NAMES:
            if s!='gap':delta=delta+predicate.response(self,u,x,front,p,memory,s,slack,closing,dv)
            return delta*active[...,None]
        if s in execution.NAMES:
            delta=delta+execution.surface(self,u,x,p,g,b,valid,front,memory,s)
            return delta*active[...,None]
        if s!='off':
            gate=front
            if s in ('task','tasklong','idmem'):gate=gate*p[...,1]
            if s in ('present','anymem'):gate=gate*p[...,1:].sum(-1)
            if s=='half':gate=gate*.5
            phi=torch.stack([dv,torch.zeros_like(dv)],-1)
            if s.startswith('z'):
                gate,phi=fast.zone(x,valid,b,g,s=='zmask')
                if s=='zreverse':phi=-phi
            W=self.coef(u).unflatten(-1,(2,2))
            change=gate[...,None]*(W*phi[...,None,:]).sum(-1)
            if s in ('long','instant','tasklong','delay','gain','anymem','idmem','plainmem'):
                change=torch.stack([change[...,0],torch.zeros_like(dv)],-1)
            if s=='gain':change=.5*torch.tanh(.3*change/.5)
            if s in ('mem','joint','long','delay','anymem','idmem','plainmem'):
                past=memory.get('adapt16',torch.zeros_like(change))
                keep=(idx==memory.get('id16',idx))&(front>0)
                state=.7*past*keep[...,None]+.3*change
                memory.update(adapt16=state,id16=idx)
                change=.5*torch.tanh((past*keep[...,None] if s=='delay' else state)/.5)
            delta=delta+change
        return delta*active[...,None]

def build(ref,surf,h,jerk):
    m=WorldModel('v2d_refresh',h)
    m.probe15=Probe16(h,ref,surf)
    if surf in ('nom','rest'):
        # Same 16 slots and capacity as Base. Preserve only nominal controls or their complement.
        def channel_mask(layer,args):
            v=args[0];t=v[...,h+32:]
            assert t.size(-1)==16
            keep=torch.zeros_like(t);keep[...,10:12]=1.
            return (torch.cat((v[...,:h+32],t*(keep if surf=='nom' else 1-keep)),-1),)
        m.context.register_forward_pre_hook(channel_mask)
    if ref=='direct':
        # Zero the 16 deterministic task channels only, same architecture and resource inputs.
        def no_task(layer,args):
            v=args[0]
            return (torch.cat([v[...,:h+32],torch.zeros_like(v[...,h+32:])],-1),)
        m.context.register_forward_pre_hook(no_task)
    m.jerk15=jerk
    return m

def prepare(net,raw):
    aux={k[2:]:v for k,v in raw.items() if k.startswith('q_')}
    b={k:v for k,v in raw.items() if not k.startswith('q_')}
    b['x']=b['x'][:,:31];b['valid']=b['valid'][:,:31]
    aux.update(active17=b['valid'][:,10],mobile17=b['x'][:,10,:,3]>1)
    if net.probe15.ref in MARKED:
        b['stable17']=(aux['series'][:,8:11]==aux['anchor'][:,None]).all(1)
    if net.probe15.ref in aligned.PRIV18:
        aligned.install(b,aux,net.probe15.ref,*event_targets(aux,b,19)[:2])
    b['ref15'],logits=net.probe15.start(b,aux)
    return b,aux,logits

def event_targets(q,b,T):
    """First confirmed 3-frame exit to open or non-null replacement, only at observable risk ticks."""
    s=q['series'];a=s[:,10]
    old=(a-1).clamp_min(0)
    v=b['valid'][:,10:11+T]
    seen=v.gather(2,old[:,None].expand(-1,T+1,-1))
    initial=(a>0)&(s[:,8:11]==a[:,None]).all(1)
    initial[:,0]=False
    eligible=(v&seen&(s[:,10:11+T]>=0)).long().cumprod(1).bool()[:,1:]&initial[:,None]
    window=s[:,9:11+T].unfold(1,3,1)
    event=(window==window[...,-1:]).all(-1)&(window[...,-1]>=0)&(window[...,-1]!=a[:,None])&eligible
    before=event.long().cumsum(1)-event.long()
    return event,eligible&(before==0),eligible

def event_loss(net,q,b):
    if net.probe15.ref not in EVENTS or not net.probe15.traces:return 0.
    traces=net.probe15.traces
    if net.probe15.ref=='split' and net.training:
        assert len(net.probe15.bce19)==len(traces)
        traces=net.probe15.bce19
    z=torch.stack(traces,1)
    y,risk,_=event_targets(q,b,z.size(1))
    extra=marked.loss(net.probe15,q,risk&y) if net.probe15.ref in ('mark','cut','contextual','split','prior') else 0.
    if net.probe15.ref=='dual':
        hit=risk&y
        null=torch.stack(net.probe15.null21,1)
        is_open=(q['series'][:,11:11+z.size(1)]==0).to(z)
        extra=(nn.functional.binary_cross_entropy_with_logits(null,is_open,reduction='none')*hit).sum()/hit.sum().clamp_min(1)
    return extra+(nn.functional.binary_cross_entropy_with_logits(z,y.float(),reduction='none')*risk).sum()/risk.sum().clamp_min(1)

def temporal(s,y,x0):
    # S,B,T,N. First sustained change from observed v10, not a causal response label.
    def onset(v):
        d=v-x0[...,3].unsqueeze(1)
        flags=(d.abs()>=.5)&(d*d.roll(1,dims=-2)>0)&(d.roll(1,dims=-2).abs()>=.5)
        flags[...,0,:]=False
        return flags.float().cummax(-2).values
    obs=onset(y[...,3]);pred=onset(s[...,3]).mean(0)
    # Restricted time to first detection (no detection by horizon -> 2.1s).
    tru=.1*(1+(1-obs).sum(1));pred_time=.1*(1+(1-pred).sum(1))
    out={'onset_ibs':(pred-obs).square().mean(1),
         'onset_time_bias':pred_time-tru,'onset_time_mae':(pred_time-tru).abs(),
         'onset_ibs_mc_corrected':((pred-obs).square()-pred*(1-pred)/(len(s)-1)).mean(1),
         'onset_miss_mass':obs[:,-1]*(1-pred[:,-1]),'onset_false_mass':(1-obs[:,-1])*pred[:,-1]}
    for j in (5,10,20):
        out['onset_brier'+str(j)]=(pred[:,j-1]-obs[:,j-1]).square()
    out['onset_rate']=obs[:,-1];out['onset_pred']=pred[:,-1]
    out['sd_v20']=s[:,:,-1,:,3].std(0)
    return out
