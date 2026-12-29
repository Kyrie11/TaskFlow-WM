"""Frozen V24 audit. Same computation with marked evaluation-only interventions."""
from tf24.model import Follow,hist,build,one,pair_values,candidates,F,torch
from types import MethodType
def restore(a,arm,weights):
    net=build(a,arm[:-4],None)
    net.load_state_dict(weights,strict=True)
    net.follow24.forward=MethodType(Replay.forward,net.follow24)
    return net.eval().requires_grad_(False)
class Replay(Follow):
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
        if test=='constantT':T=1.72+zero
        if test=='noDamp':kd=zero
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
            if test=='oldMix':posterior=b['ref15']
            if test=='emptyMix':posterior=one(idx*0,x)
            if test=='massOnly':
                # Collapse nonempty probability onto the fresh positive. Keep
                # the original posterior elsewhere, including open positions.
                mass=posterior[...,1:].sum(-1,keepdim=True)
                prior=mass*cur+(1-mass)*one(idx*0,x)
                posterior=torch.where((idx>0)[...,None],prior,posterior)
            target=(1-w[...,None])*cur+w[...,None]*posterior
        if 'actor25' in b:
            assert not self.training
            who=b['actor25']&(t>=b['start25'])&(t<b['start25']+5)
            if test in ('true','trueHalf'):repl=one(b['truth25'],x)
            elif test=='old':repl=b['ref15']
            elif test=='null':repl=one(idx*0,x)
            elif test=='online':repl=target
            else:raise ValueError(test)
            target=torch.where(who[...,None],repl,target)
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
        if test=='half':f=f*.5
        if test=='halfNew':
            f=torch.where(stable&(idx>0)&(idx!=b['ref15'].argmax(-1)),.5*f,f)
        if test=='trueHalf':f=torch.where(who,.5*f,f)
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

