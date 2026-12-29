"""Additive transfer tests on a frozen, unmodified V23 JointAdapter. All inputs public."""
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F
from taskflow.model import WorldModel
from taskflow.physics import step,bounds
from tf23.model import build as previous,pair_values
from tf24.model import hist
from .config import TASK,RESP

def classifier(a):
    net=previous(a,'joint');p=net.probe15
    def remember(module,args):
        if p.training:p.bce_live=args[0]
    def local(module,args,out):
        if p.training:
            x=p.bce_live;v=x.detach()+.25*(x-x.detach())
            p.rawopen[-1]=module[2](module[1](module[0](v))).squeeze(-1)
            del p.bce_live
    p.rate.register_forward_pre_hook(remember);p.open21.register_forward_hook(local)
    return net

def fc(n,d):
    block=nn.Sequential(nn.Linear(n,24),nn.SiLU(),nn.Linear(24,d))
    nn.init.zeros_(block[-1].weight);nn.init.zeros_(block[-1].bias)
    return block

def soft(m):return .2*F.softplus(-m/2)
def exposure(x,b,m,dv):
    # The same public state, same follower CV trajectory and same resource at
    # both horizons. Project the displacement, rotated support and speed.
    e=x[:,0];u=torch.stack((x[...,2].cos(),x[...,2].sin()),-1)
    y=e;L,W=b['size'][:,0].unbind(-1)
    def box(ego):
        theta=ego[:,None,2]-x[...,2]
        return .5*(L[:,None]*theta.cos().abs()+W[:,None]*theta.sin().abs())
    shifts=[];delta=[];viol=[]
    for h in (.5,1.):
        y=step(y,e[...,4:6],dt=.5,substeps=4)
        ref=e[:,:2]+h*e[:,3:4]*u[:,0]
        dg=((y[:,:2]-ref)[:,None]*u).sum(-1)+box(e)-box(y)
        dvel=y[:,None,3]*(y[:,None,2]-x[...,2]).cos()-e[:,None,3]*(e[:,None,2]-x[...,2]).cos()
        r=m+h*dv
        shifts.append(dg);delta.append(dvel);viol.append(soft(r+dg)-soft(r))
    return (y[:,None,3]-e[:,None,3]).expand_as(m),shifts,delta,viol

def observed(e,prev,x,b,m,dv):
    # Already-visible last interval only. Shift ONLY ego; use current factual
    # follower state in both calculations, without private A_t or labels.
    h=x[...,2];u=torch.stack([h.cos(),h.sin()],-1)
    uv=torch.stack([prev[:,2].cos(),prev[:,2].sin()],-1)
    ref=prev[:,:2]+.1*uv*prev[:,3:4]
    L,W=b['size'][:,0].unbind(-1)
    def box(state):
        a=state[:,None,2]-h
        return .5*(L[:,None]*a.cos().abs()+W[:,None]*a.sin().abs())
    dg=((e[:,:2]-ref)[:,None]*u).sum(-1)+box(prev)-box(e)
    du=e[:,None,3]*(e[:,None,2]-h).cos()-prev[:,None,3]*(prev[:,None,2]-h).cos()
    shift=[dg+q*du for q in (.5,1.)]
    cost=[soft(m+q*dv)-soft(m+q*dv-r) for q,r in zip((.5,1.),shift)]
    return (e[:,None,3]-prev[:,None,3]).expand_as(m),shift,[du,du],cost

FIELDS='target_v target_err damp pair_logit correction response_logit rec impact impulse delta_gap delta_v da_track da_damp da_pair da_response da_impact da_total is_switch is_open is_unknown feedback_gain offset_raw'.split()
class Patch(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.test='normal'
        self.plan=fc(6,3);self.pair=fc(4,1);self.surface=fc(4,5)
        self.const=nn.Parameter(torch.zeros(5))
    def forward(self,x,mask,b,mem,mu,log):
        v=x[...,3];a=x[...,4];z=v*0;test=self.test;arm=self.arm
        t=mem['tick'];g=mem['geo15'][1]
        active=mask.clone();active[:,0]=False
        idx=torch.where(g['front_mask']&(g['front_gap']<=60),g['front_index']+1,0)
        idx=idx.masked_fill(g['lane_id']<0,-1)
        prev=mem.get('lead25',idx);mem['lead25']=idx
        change=(idx>0)&(prev>0)&(idx!=prev)
        pulse=torch.where(change,torch.ones_like(v),.65*mem.get('pulse25',z))*(idx>0)
        mem['pulse25']=pulse
        if not t:
            o=self.plan(hist(x,b))
            mem['pref25']=(v,4*o[...,0].tanh(),.18*o[...,1].tanh(),.12*o[...,2].tanh())
        v0,off,gain,drag=mem['pref25']
        anchor=v if arm=='offset' or test=='recenter' else v0
        ref=(anchor+off).clamp(0,35)
        # Dynamic goal is bounded. signed feedback allows the experiment to
        # reject restoration if the strong parent already over-corrects.
        drive=.08*off+gain*(ref-v)
        damp=-drag*a
        if test=='noDamp':damp=z
        if arm not in TASK+['combo'] or test=='noTrack':drive=damp=z
        base=.18*torch.tanh((drive+damp)/.18)
        withoutD=.18*torch.tanh(drive/.18)
        m0,dvs,ok,_=pair_values(x,b,mask)
        slot=(idx-1).clamp_min(0)[...,None]
        get=lambda w:w.gather(2,slot).squeeze(-1)
        m=get(m0);dv=get(dvs);good=(idx>0)&get(ok)&active
        gap=m+2+1.2*v
        cost=.5*(soft(m+.5*dv)+soft(m+dv))
        pair=z
        if arm in ('gap','margin','boundary','combo') and test!='noPair':
            # Preserve raw speed and gap in BOTH arms. The fourth column is
            # redundant raw gap in gap, and the derived pressure otherwise.
            col=gap/30 if arm=='gap' else cost
            inp=torch.stack([gap/30,dv/10,v/20,col],-1).clamp(-4,4)
            pair=good*.16*self.pair(inp).squeeze(-1).tanh()
            if arm in ('boundary','combo'):pair=pair*pulse
        rec=good&(idx==1)
        response=impact=impulse=dg=du=noimpact=z
        if arm in RESP+['combo']:
            seen=arm in ('observed','observedCost')
            if seen:
                if t==0:rec=rec&b['valid'][:,9,0:1]
                prev_e=mem.get('ego25',b['x'][:,9,0])
                sp,sh,vel,c=observed(x[:,0],prev_e,x,b,m0[...,0],dvs[...,0])
                mem['ego25']=x[:,0]
            else:sp,sh,vel,c=exposure(x,b,m0[...,0],dvs[...,0])
            dg=sh[-1];du=vel[-1];impact=.5*(c[0]+c[1])
            # Two temporal pressure features (amount and change) plus
            # speed and projected physical changes. Indicator has matched slots.
            ctx=torch.stack([v/20,dv/10,m/15,a/4],-1).clamp(-3,3)
            w=self.const if arm=='linear' else self.surface(ctx)
            features=[sp/3,du/3,dg/2,4*impact,4*(c[1]-c[0])]
            if arm=='speed':features=[sp/3]*5
            if arm=='project':features[3:]=[vel[0]/3,sh[0]/2]
            if arm=='indicator':features[3:]=[sp/3*(q.abs()>1.e-3) for q in c]
            if test=='fixedGate':features[3:]=[sp/3*(q.abs()>1.e-3) for q in c]
            # Surface ablations are always paired at the same weights.
            if seen:
                features=[sp/.3,du/.3,dg/.3,40*impact,40*(c[1]-c[0])]
                if arm=='observed':features[3:]=[sh[0]/.3,(sh[1]-sh[0])/.3]
            basis=torch.stack(features,-1).clamp(-4,4)
            raw=basis*w
            bare=raw[...,:3].sum(-1)
            impulse=bare+raw[...,3:].sum(-1)*({'noImpact':0,'flip':-1}.get(test,1))
            last=mem.get('resp25',z)
            now=rec*(.30*impulse+.70*last)
            mem['resp25']=now
            response=.22*torch.tanh((last*rec if test=='delay' else now)/.22)
            noimpact=.22*torch.tanh(rec*(.3*bare+.7*last)/.22)
            if test=='mute':response=noimpact=z
            if test=='moveRecipient':
                ids=torch.arange(v.size(-1),device=v.device).expand_as(active)
                sorted_ids=ids.masked_fill(~active,v.size(-1)).sort(1).values
                rank=active.long().cumsum(1)%active.sum(1,keepdim=True).clamp_min(1)
                other=sorted_ids.gather(1,rank).clamp_max(v.size(-1)-1)
                response=response.gather(1,other)*active
                noimpact=noimpact.gather(1,other)*active
        correction=(base+pair+response)*active
        total=mu+correction
        if test in ('fixedScale','varyingScale'):
            w=self.calibration[test]
            vol=mem.get('vol25',z)
            mem['vol25']=.75*vol+.25*(a-mem.get('a25',a)).abs()
            mem['a25']=a
            cv=(pulse+(idx<0).float()+(cost*good-mem.get('cost25',cost*good)).abs()).clamp(0,1)
            mem['cost25']=cost*good
            log=(log+1.2*(w[0]+w[1]*cv+w[2]*vol).tanh()).clamp(-3,1)
        diag=None
        if mem.get('save25',False):
            l,h=bounds(x)
            def diff(term):return .5*(h[...,0]-l[...,0])*(total.tanh()-(total-term*active).tanh())
            diag=(ref,ref-v,damp,pair,correction,response,rec.float(),impact*rec,impulse*rec,dg*rec,du*rec,
                  diff(base),diff(base-withoutD),diff(pair),diff(response),diff(response-noimpact),
                  diff(correction),change.float(),(idx==0).float(),(idx<0).float(),gain,off)
        return total,log,diag

def decide(self,x,mask,b,h,anchor=None,prepared=None,memory=None):
    # Keep gradients through the frozen dynamics and attained geometry.
    mu,log,h=WorldModel.decide(self,x,mask,b,h,anchor,prepared,memory)
    memory['save25']=getattr(self.probe15,'monitor20',False)
    val,sig,d=self.follow24(x,mask,b,memory,mu[...,0],log[...,0])
    if d is not None:
        if not memory['tick']:self.track25=[]
        self.track25.append(d)
    return torch.stack((val,mu[...,1]),-1),torch.stack((sig,log[...,1]),-1),h

def build(a,arm,weights):
    m=previous(a,'jointAdapter')
    m.load_state_dict(weights,strict=True)
    m.requires_grad_(False)
    m.follow24=Patch(arm)
    m.decide=MethodType(decide,m)
    return m
