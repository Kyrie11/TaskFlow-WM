"""Single observable replacement only. 0 is an unresolved successor (empty support)."""
import torch
from torch import nn
from taskflow.oracle15 import one,relative
from taskflow.episodes15 import candidates

def heads():
    def mlp(n):return nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,1))
    hazard=mlp(16)
    nn.init.constant_(hazard[-1].bias,-5.)
    return mlp(15),hazard

def start(x,b,valid,anchor):
    # X0 plus .4 s evidence. Retain every observed non-self alternative,
    # including adjacent-lane entrants and vehicles currently behind.
    ok=valid[:,None,:]&valid[:,:,None]&~torch.eye(x.size(1),dtype=torch.bool,device=x.device)[None]
    ok=ok&~anchor[...,1:].bool()
    r=relative(b['x'][:,10])
    seen=b['valid'][:,6:11].all(1)
    m=(seen[:,None,:]&seen[:,:,None])[...,None]
    return ok,torch.cat([r,(r-relative(b['x'][:,6]))*m,m.to(x)],-1)

def transition(probe,x,b,valid,mem,anchor,tick,mode,context):
    if not tick:
        mem['init17']=start(x,b,valid,anchor)
        probe.marks=[];probe.ce18=[];probe.bce19=[]
        return anchor
    ok,hist=mem['init17']
    rel=relative(x)
    # Severity relative to the old lead, and motion toward the focal corridor.
    old=(anchor[...,1:,None]*rel).sum(-2)
    toward=hist[...,1].abs()-rel[...,1].abs()
    gap=old[:,:,None,0]-rel[...,0]
    feats=torch.cat([hist,rel,toward[...,None],gap[...,None]],-1)
    logits=probe.mark(feats).squeeze(-1).masked_fill(~ok,-1e4)
    mask=ok.any(-1)
    def dist(log):
        return torch.cat([(~mask).to(x)[...,None],log.softmax(-1)*mask[...,None]],-1)
    prob=dist(logits)
    # forward + 3 lateral, prefer feasible candidates, fall back to all observed
    feasible,cost=candidates(x,valid)
    if mode in ('prior','soft') or getattr(probe,'prior20',False):
        # Geometry prior over the entire observed alternative set. No hard truncation.
        prior=-(cost.detach()/8).clamp_max(9)-3*(~feasible).float()
        def residual(feat):
            raw=probe.mark(feat).squeeze(-1)
            return (prior+2*raw.tanh()).masked_fill(~ok,-1.e4)
        prob=dist(prior.masked_fill(~ok,-1.e4) if mode=='soft' else residual(feats))
        if mode=='prior' and probe.training:probe.ce18.append(dist(residual(feats.detach())))
    nearest=torch.where(mask,(cost+1.e4*(~feasible)).masked_fill(~ok,1.e8).argmin(-1)+1,0)
    near=one(nearest,x)
    best=(near[...,1:,None]*feats).sum(-2)
    own=torch.stack((x[...,3]/20,x[...,4]/5,mask.to(x),torch.full_like(x[...,3],tick/20)),-1)
    lh=probe.hazard(torch.cat([own,old,best[...,9:13],best[...,13:],best[...,4:6]],-1)).squeeze(-1)
    allowed=b['stable17']&(anchor[...,1:].sum(-1)>0)&(tick>=3)
    lh=lh.masked_fill(~allowed,-50.)
    if mode in ('contextual','split','rule','prior','soft','dual','forced') or getattr(probe,'contextual18',False):
        # Match the post-event contextual inputs. Scores are recomputed on attained states.
        from taskflow.oracle15 import readout
        z=readout(x,anchor,mode)
        inputs=torch.cat([context,z,torch.zeros_like(z[...,:1])],-1)
        lh=probe.rate(inputs).squeeze(-1)
        if mode=='split' and probe.training:
            probe.bce19.append(probe.rate(inputs.detach()).squeeze(-1).masked_fill(~allowed,-50.))
        lh=lh.masked_fill(~allowed,-50.)
    if mode in ('cut','contextual','split') and probe.training:
        # Identical forward CE, gradient to the mark MLP only. The motion path is unchanged.
        probe.ce18.append(dist(probe.mark(feats.detach()).squeeze(-1).masked_fill(~ok,-1e4)))
    if mode in ('near','rule','forced'):prob=near
    if mode=='dual':
        # Observed first exit. Conditional mark is open vs nearest alternative.
        # Auxiliary probability only uses detached context. No future codes enter forward.
        logit=probe.open21(inputs.detach()).squeeze(-1)
        probe.null21.append(logit)
        mass0=logit.sigmoid()[...,None]
        prob=(1-mass0)*near+mass0*one(torch.zeros_like(nearest),x)
    if mode=='uniform':prob=dist(torch.zeros_like(logits).masked_fill(~ok,-1e4))
    if mode in ('clock','teacher'):
        if probe.training:raise ValueError('privileged replay')
        lh=torch.where(b['forced17'][:,tick-1],torch.full_like(lh,50.),torch.full_like(lh,-50.))
        if mode=='teacher':prob=one(b['teacher17'][:,tick-1],x)
    if 'force20' in b:
        # Intervention on one focal actor. Other policies stay online.
        if probe.training:raise ValueError('evaluation only')
        who=b['force20']
        at=(b['when20']==tick)&who
        lh=torch.where(who,torch.where(at,50.,-50.).to(x),lh)
        label=b['what20']
        prob=torch.where((who & (label>=0))[...,None],one(label,x),prob)
    # Mark labels and boundary supervision are read only in loss/metrics.
    if 'reset_uniform' not in b:probe.marks.append((prob,near))
    prev=mem.get('surv17',torch.ones_like(lh))
    mass=prev*lh.sigmoid()
    surv=prev*torch.sigmoid(-lh)
    mem['surv17']=surv
    if 'reset_uniform' in b:
        switch=b['reset_uniform']>=surv
        first=switch&~mem.get('fired17',torch.zeros_like(switch))
        cdf=prob.cumsum(-1)
        j=(cdf<=b['mark_uniform'][...,None]*cdf[...,-1:]).long().sum(-1).clamp_max(x.size(1))
        new=torch.where(first[...,None],one(j,x),mem.get('p17',anchor))
        mem.update(fired17=switch,p17=new)
        probe.traces.append(switch.to(x))
        return new
    mem['mix17']=mem.get('mix17',torch.zeros_like(anchor))+mass[...,None]*prob
    probe.traces.append(lh)
    return surv[...,None]*anchor+mem['mix17']

def targets(q,T):
    return q['series'][:,11:11+T].clamp_min(0).long()

def lookup(p,t):
    return p.gather(-1,t[...,None]).squeeze(-1)

def loss(probe,q,mask):
    probs=torch.stack(probe.ce18 or [r[0] for r in probe.marks],1)
    t=targets(q,probs.size(1))
    possible=q['active17'][:,None].expand(-1,probs.size(1),-1).gather(2,(t-1).clamp_min(0))
    keep=possible&mask
    return -(lookup(probs,t).clamp_min(1e-12).log()*keep).sum()/keep.sum().clamp_min(1)

def metrics(rows,logs,q,event,risk,valid,groups,vals):
    pred,near=[torch.stack(r,1) for r in zip(*rows)]
    t=targets(q,19)
    hit=event&risk
    label=(t*hit).sum(1)
    supports=(label==0)|q['active17'].gather(1,(label-1).clamp_min(0))
    groups['confirmed']=valid&hit.any(1)
    groups['reachable']=groups['confirmed']&supports
    groups['mobile_confirmed']=groups['confirmed']&q['mobile17']
    for name,p in [('mark',pred),('closest',near)]:
        vals[name+'_hit']=((p.argmax(-1)==t)&hit).any(1).float()
        vals[name+'_mass']=(lookup(p,t)*hit).sum(1)
    vals['mark_hit_minus_near']=vals['mark_hit']-vals['closest_hit']
    vals['mark_support']=supports.float()*hit.any(1)
    # Deterministic soft-path competing bucket scores. Not averaged over noisy motion.
    h=torch.stack(logs,1).sigmoid()
    surv=(1-h).cumprod(1)
    weights=h*torch.cat([torch.ones_like(surv[:,:1]),surv[:,:-1]],1)
    pi=(weights[...,None]*pred).sum(1)
    yes=hit.any(1)
    vals['joint19']=surv[:,-1].square()+pi.square().sum(-1)+1-2*torch.where(yes,lookup(pi,label),surv[:,-1])
    vals['soft_event19']=(1-surv[:,-1]-yes.float()).square()
