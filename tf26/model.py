"""Controlled first-exit proxy. Only public observations/attained states enter a decision.
Training uses a soft mass recursion. Sampled evaluation uses one categorical exit per path.
"""
import torch
from torch import nn
from types import MethodType
from taskflow.model import WorldModel
from tf23.model import pair_values
from tf25.model import build as previous,fc,hist,observed,soft
from .config import BASE,PLAN,EVENT

class Head(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.test='normal'
        self.plan=fc(6,3)
        self.coef=fc(4,6)
        self.pulse=fc(5,1)
        self.mark=fc(11,2)
        self.adjust=fc(5,2)
        self.const=nn.Parameter(torch.zeros(6))
        self.record=False
    def forward(self,x,valid,b,mem):
        arm,test=self.arm,self.test
        t=mem['tick']
        v,a=x[...,3],x[...,4]
        z=v*0
        active=valid.clone()
        active[:,0]=False
        if t==0:
            self.law=[]
            self.sampled=[]
            self.diag=[]
        if arm in BASE:return z
        if arm in PLAN:
            if not t:
                w=self.plan(hist(x,b)).tanh()
                mem['plan26']=(v,4*w[...,0],.18*w[...,1],.12*w[...,2])
            v0,off,gain,drag=mem['plan26']
            ref=v0 if arm=='anchor' and test!='recenter' else v
            drive=.08*off+gain*((ref+off).clamp(0,35)-v)
            correction=(drive if arm!='damp' else z)-(drag*a if arm!='bias' else z)
            return .18*torch.tanh(correction/.18)*active
        g=mem['geo15'][1]
        idx=torch.where(g['front_mask']&(g['front_gap']<=60),g['front_index']+1,0)
        idx=idx.masked_fill(g['lane_id']<0,-1)
        prev=mem.get('idx26',idx)
        if not t:
            mem['first26']=b['initial26']
            mem['eligible26']=b['eligible26']
        old=mem['first26']
        mem['idx26']=idx
        change=(idx>0)&(prev>0)&(prev!=idx)
        mm,dd,ok,_=pair_values(x,b,valid)
        def take(u,i):return u.gather(2,(i-1).clamp_min(0)[...,None]).squeeze(-1)
        good=(idx>0)&take(ok,idx)&active
        m=take(mm,idx)*good
        dv=take(dd,idx)*good
        oldok=(old>0)&take(ok,old)&active
        om=take(mm,old)*oldok
        od=take(dd,old)*oldok
        pressure=lambda u,d:.5*(soft(u+.5*d)+soft(u+d))
        level=pressure(m,dv)*good
        delta=level-mem.get('level26',level)
        mem['level26']=level
        ctx=torch.stack([v/20,dv/10,m/15,a/4],-1).clamp(-3,3)
        pair=torch.cat([ctx,delta.clamp(-3,3)[...,None]],-1)
        # Preserve the same raw coordinates for every cost contrast.
        rec=good&(idx==1)
        if not t:rec=rec&b['valid'][:,9,0:1]
        sp,dx,du,c=observed(x[:,0],mem.get('ego26',b['x'][:,9,0]),x,b,mm[...,0],dd[...,0])
        mem['ego26']=x[:,0]
        raw=[sp/.3,du[-1]/.3,dx[0]/.3,dx[1]/.3]
        cost=torch.stack([40*c[0],40*c[1]],-1).clamp(-4,4)
        feat=torch.stack(raw,-1).clamp(-4,4)
        tail=cost
        if arm in ('project','markGeo'):tail=feat[...,2:]
        if test=='noCost':tail=cost*0
        if test=='flip':tail=-cost
        basis=torch.cat([feat,tail*0 if test=='noExecCost' else tail],-1)
        if arm=='speed':basis=feat[...,:1].expand_as(basis)
        w=self.const if arm=='fixed' else self.coef(ctx)
        last=mem.get('resp26',z)
        now=rec*(.3*(basis*w).sum(-1)+.7*last)
        mem['resp26']=now
        response=.18*torch.tanh((rec*last if test=='delay' else now)/.18)
        if arm=='pulse' or test=='mute':response=z
        if test=='wrong':
            ids=torch.arange(v.shape[1],device=x.device).expand_as(active)
            order=ids.masked_fill(~active,v.shape[1]).sort(1).values
            k=active.long().cumsum(1)%active.sum(1,keepdim=True).clamp_min(1)
            response=active*response.gather(1,order.gather(1,k).clamp_max(v.shape[1]-1))
        pulse=z
        if arm in ('pulse','joint') and test!='noPulse':
            decay=torch.where(change,torch.ones_like(z),.65*mem.get('pulse26',z))*good
            mem['pulse26']=decay
            pulse=.12*decay*self.pulse(pair).squeeze(-1).tanh()
        event=z
        if arm in EVENT:
            # Old positive role at previous boundary. A log exit at t is consumed by
            # decision t, never by the interval whose endpoint established the exit.
            lag=mem.get('expo26',torch.zeros_like(cost))
            mem['expo26']=(feat[...,2:] if arm=='markExec' else tail)*rec[...,None]
            if t:
                eligible=mem['eligible26']
                evidence=lag if test!='noEventCost' else lag*0
                u=torch.cat([ctx,torch.stack([om/15,od/10,oldok.float(),
                       (idx==0).float(),((idx>0)&(idx!=old)).float()],-1),evidence],-1)
                logits=self.mark(u.detach().clamp(-4,4))-5
                if t<3:logits=logits*0-1.e4  # three consecutive changed frames required
                lp=torch.cat([z[...,None],logits],-1).log_softmax(-1)
                prob=lp.exp()
                self.law.append(lp)
                alive=mem.get('alive26',eligible.float())
                mass=alive[...,None]*prob[...,1:]
                if 'uniform26' in b and test!='soft':
                    u=b['uniform26'][:,t-1]
                    mass=alive[...,None]*torch.stack([u<prob[...,1],(u>=prob[...,1])&(u<prob[...,1:].sum(-1))],-1)
                if 'uniform26' in b and test!='soft':self.sampled.append(mass)
                mem['alive26']=(alive-mass.sum(-1)).clamp(0,1)
                # A mark starts a transient. Do not invent a new object in unknown geometry.
                marks=mass+.65*mem.get('marks26',torch.zeros_like(mass))
                mem['marks26']=marks
                enabled=torch.stack([idx==0,good&(idx!=old)],-1)
                event=.12*(marks*enabled*self.adjust(pair).tanh()).sum(-1)
                if test=='noEvent':event=z
        if self.record:self.diag.append(torch.stack([rec.float(),response.abs(),pulse.abs(),event.abs(),change.float()],-1))
        return (response+pulse+event)*active

def decide(self,x,mask,b,h,anchor=None,prepared=None,memory=None):
    mu,log,h=WorldModel.decide(self,x,mask,b,h,anchor,prepared,memory)
    a=self.head26
    orig=mu[...,0]
    if a.arm not in PLAN+['strong']:
        self.follow24.test='noDamp' if a.test=='noDamp' else 'normal'
        orig=self.follow24(x,mask,b,memory,orig,log[...,0])[0]
    delta=a(x,mask,b,memory)
    return torch.stack([orig+delta,mu[...,1]],-1),log,h

def build(a,arm,weights):
    base={k:w for k,w in weights.items() if not k.startswith('follow24.')}
    net=previous(a,'offset',base)
    net.load_state_dict(weights,strict=True)
    net.requires_grad_(False)
    net.head26=Head(arm)
    net.decide=MethodType(decide,net)
    return net

def event_nll(law,q,b):
    from tf22.model import event_targets
    lp=torch.stack(law,1)
    ev,risk,_=event_targets(q,b,19)
    # Only the same public stable prefix is eligible. Missing future labels censor.
    risk=risk&b['eligible26'][:,None]
    target=ev.long()*(1+(q['series'][:,11:30]>0).long())
    loss=-lp.gather(-1,target[...,None]).squeeze(-1)
    return (loss*risk).sum()/risk.sum().clamp_min(1)
