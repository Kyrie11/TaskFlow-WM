"""First-confirmation proxy experiments. Only privileged arms can access future codes."""
import torch
from taskflow.oracle15 import one
from taskflow.episodes15 import candidates
PRIV18=('gold','foil','early','timed')
NEW=('cut','noce','contextual','split','rule','prior','soft')
PREF=('shrink','filtered','memorygoal','staticgoal')
def labels(q,b,event,risk):
    hit=event&risk
    label=(q['series'][:,11:30]*hit.long()).sum(1)
    seen=b['valid'][:,10].gather(1,(label-1).clamp_min(0))
    ok=hit.any(1)&seen
    x=b['x'][:,10]
    plausible,cost=candidates(x,b['valid'][:,10])
    cand=plausible&~one(q['anchor'],x)[...,1:].bool()&~one(label,x)[...,1:].bool()
    other=cost.masked_fill(~cand,1.e6).argmin(-1)+1
    contrast=ok&cand.any(-1)
    # If there is no plausible wrong candidate, leave the true one unchanged.
    return hit,ok,label,torch.where(contrast,other,label),contrast

def install(b,q,r,event,risk):
    assert r in PRIV18
    hit,ok,label,wrong,_=labels(q,b,event,risk)
    t=hit.long().argmax(1)+1
    if r=='early':t=t-2
    if r=='timed':
        # Timing only: hide identity after the first supported event.
        label=torch.zeros_like(label)
    b['at18']=torch.where(ok,t,torch.full_like(t,100))
    b['dest18']=wrong if r=='foil' else label

def slices(q,b,valid,event,risk,obs):
    hit,ok,_,_,contest=labels(q,b,event,risk)
    eligible=valid&(obs[:,-1]|hit.any(1))
    return dict(confirmed=valid&hit.any(1),reachable=valid&ok,mobile_confirmed=valid&hit.any(1)&q['mobile17'],
             contest=valid&contest,early_event=valid&ok&hit[:,:10].any(1),
             late_event=valid&ok&~hit[:,:10].any(1),stable_risk=eligible&~hit.any(1),
             risk19=eligible)

def full_scores(rows,logs,q,event,risk,vals):
    # Soft-path probabilities, unlike the sampled reset_brier scores.
    p=torch.stack([a for a,_ in rows],1)
    h=torch.stack(logs,1).sigmoid()
    S=(1-h).cumprod(1)
    w=h*torch.cat([torch.ones_like(S[:,:1]),S[:,:-1]],1)
    joint=w[...,None]*p
    hit=event&risk
    y=q['series'][:,11:30].clamp_min(0).long()
    true_cell=(joint.gather(3,y[...,None]).squeeze(-1)*hit).sum(1)
    vals['time_joint19']=1+S[:,-1].square()+joint.square().sum((1,3))-2*torch.where(hit.any(1),true_cell,S[:,-1])
    vals['time_ibs19']=((1-S)-hit.float().cumsum(1)).square().mean(1)
    vals['time_mass19']=(w*hit).sum(1)
    vals['mass_error19']=(S[:,-1]+joint.sum((1,3))-1).abs()
    vals['joint_true19']=true_cell

def preference(net,r,x,mem,tick,z):
    if not tick:mem['birth18']=x[...,3]
    d=mem['birth18']-x[...,3]
    u=-d/2
    if r=='shrink':err=.3*d
    else:
        if r in ('memorygoal','staticgoal'):
            # Same target channels and weights. Only the time filter changes.
            ctx=torch.stack([x[...,4]/5,z[...,2],z[...,4],z[...,1]],-1)
            u=u+net.goal(ctx).squeeze(-1)
        if r in ('filtered','memorygoal'):
            u=.7*mem.get('xi18',torch.zeros_like(u))+.3*u
            mem['xi18']=u
        err=d+2*u.tanh()
    return torch.cat([err[...,None]/10,z[...,1:]],-1)
