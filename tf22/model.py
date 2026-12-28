"""Restricted mechanisms; old classes and checkpoint layouts stay untouched."""
import torch
from torch import nn
from taskflow.oracle15 import one,readout
from tf21.model import build as legacy, Probe16, prepare, event_loss,event_targets,MARKED,EVENTS
from tf21 import marked
from tf20 import execution

class Study(Probe16):
    def forward(self,h,x,valid,b,memory):
        tag=self.surf
        if tag in ('copy','core','yaw','noyaw'):
            # Base has no extra reference; input-channel treatment is a context hook.
            return self.res(torch.cat([h,readout(x,b['ref15'],'base')],-1))*self.active(valid)[...,None]
        if not (self.ref=='dual' and tag=='maint') and tag not in ('rescue','openonly','newonly','level','pulse','disabled'):
            return super().forward(h,x,valid,b,memory)
        _,g=memory['geo15']
        idx=torch.where(g['front_mask']&(g['front_gap']<=60),g['front_index']+1,0)
        idx=idx.masked_fill(g['lane_id']<0,-1)
        active=self.active(valid)
        cur=one(idx,x)*active[...,None]
        t=memory['tick']
        if t==0:self.traces=[];self.null21=[]
        old=b['ref15']
        if self.ref=='dual':
            # The event law remains the Dual law. An execution fallback does not
            # rewrite the event label, selected mark or the likelihood.
            p=marked.transition(self,x,b,valid,memory,old,t,'dual',h)
            prev=memory.get('prev22',idx)
            consistent=(idx==prev)&(idx>=0)&active&(t>=1)
            first=old.argmax(-1)
            ok=(first>0)&b['stable17']&(idx!=first)&consistent
            use=ok&((idx>0) if tag=='newonly' else (idx==0) if tag=='openonly' else (idx>=0))
            if tag=='maint':use=torch.zeros_like(use)
            if getattr(self,'monitor20',False):
                if t==0:self.trace22=[]
                self.trace22.append((use.float(),p,torch.where(use[...,None],cur,p)))
            p=torch.where(use[...,None],cur,p)
            memory['prev22']=idx
        else:p=cur
        u=torch.cat([h,readout(x,p,self.ref)],-1)
        front=((g['front_id']==b['ids'][:,0:1])&g['front_mask']).float()
        delta=self.res(u)+execution.surface(self,u,x,p,g,b,valid,front,memory,'maint')
        if tag in ('level','pulse'):
            # Boundary on attained geometry. Require consecutive positive identities.
            prev=memory.get('idx22',idx)
            changed=(idx>0)&(prev>0)&(idx!=prev)
            pulse=torch.where(changed,torch.ones_like(x[...,3]),.65*memory.get('pulse22',torch.zeros_like(x[...,3])))*(idx>0)
            memory.update(idx22=idx,pulse22=pulse)
            gap=(g['front_gap']-2-1.2*x[...,3])/10
            z=torch.stack([torch.ones_like(gap),gap.clamp(-3,3),(g['front_dv']/10).clamp(-3,3)],-1)
            w=pulse if tag=='pulse' else (idx>0).to(x)
            a=.25*torch.tanh(self.adapt22(z).squeeze(-1))*w
            if getattr(self,'monitor20',False):
                if t==0:self.amp22=[]
                self.amp22.append((w,a.abs()))
            delta=delta+torch.stack([a,a*0],-1)
        return delta*active[...,None]
    @staticmethod
    def active(valid):
        out=valid.clone();out[:,0]=False
        return out

def build(ref,surf,h,jerk):
    if surf not in ('copy','core','yaw','noyaw','pulse','level','rescue') and ref!='dual':
        return legacy(ref,surf,h,jerk)
    m=legacy(ref,'off',h,jerk)
    # Restore the identical stream, including the forked auxiliary modules.
    with torch.random.fork_rng(devices=[]):
        p=Study(h,ref,surf);p.load_state_dict(m.probe15.state_dict())
        if surf in ('level','pulse'):
            p.adapt22=nn.Linear(3,1,bias=False)
            nn.init.zeros_(p.adapt22.weight)
    m.probe15=p
    if surf in ('copy','core','yaw','noyaw'):
        def change(layer,args):
            v=args[0];tail=v[...,h+32:];new=torch.zeros_like(tail)
            if surf=='copy':
                # Fourteen duplicated, already visible resource values. No new observation.
                new[...,:10]=v[...,h+16:h+26]
                new[...,12:]=v[...,h+26:h+30]
            elif surf=='yaw':
                new[...,7]=tail[...,7]
            elif surf=='noyaw':
                new=tail.clone()
                new[...,7]=0.;new[...,10:12]=0.
            else:
                new[...,5:9]=tail[...,5:9];new[...,14:]=tail[...,14:]
            return (torch.cat([v[...,:h+32],new],-1),)
        m.context.register_forward_pre_hook(change)
    return m
