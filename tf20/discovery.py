"""Residual two-state controls with the same fitted AR + two-scale noise.
States modulate predicted velocity increments. No semantic labels."""
import argparse,json
from pathlib import Path
import numpy as np
from .diagnose import controls,history_control

def transitions(f,o,kind):
    active=f>0;pair=active[:,1:]&active[:,:-1]
    if kind in ('soft25','soft50','soft75','hard'):
        retain={'hard':0.,'soft25':.25,'soft50':.5,'soft75':.75}[kind]
        return .98*pair*o[:,:-1]*np.where(f[:,1:]!=f[:,:-1],retain,1.)
    if kind=='episode':pair&=f[:,1:]==f[:,:-1]
    elif kind=='placebo':
        # Same frequency per actor, moved among visible adjacent lead pairs.
        # Noncausal schedule, diagnostic only.
        reset=pair&(f[:,1:]!=f[:,:-1])
        rng=np.random.default_rng(17)
        order=np.argsort(np.where(pair,rng.random(pair.shape),2.),axis=1)
        pair&=np.argsort(order,axis=1)>=reset.sum(1,keepdims=True)
    elif kind=='iid':pair[:]=False
    elif kind=='slow':pair=np.ones_like(pair)
    elif kind!='carry':raise ValueError(kind)
    return .98*pair*o[:,:-1]

def calc(D,base,theta,kind,fit=False):
    X,y,f,o=D
    beta,var,pi=base
    mu=history_control(D)@beta
    # Identical features and signed residual modulation in every stateful arm.
    A=X[...,3:].astype(float)
    shift=A@theta
    err=y-mu
    signs=np.array([-1.,1.])
    ll=-.5*np.log(2*np.pi*var)+np.log(pi)-.5*(err[...,None]-shift[...,None]*signs)[...,None]**2/var
    log=np.logaddexp(ll[...,0],ll[...,1])
    log=np.where(o[...,None],log,0.)
    norm=log.max(-1)
    l=np.exp(log-norm[...,None])
    if kind=='compatible':
        # Measured new vs old geometry, attenuate at a discontinuous change.
        change=f[:,1:]!=f[:,:-1]
        z=np.abs(np.diff(X[...,4],axis=1))*2+np.abs(np.diff(X[...,5],axis=1))*2
        rho=transitions(f,o,'carry')*np.where(change,.5*np.exp(-z),1.)
    else:rho=transitions(f,o,kind)
    p=np.empty_like(mu);post=np.empty_like(mu);nll=np.empty_like(mu)
    for t in range(f.shape[1]):
        p[:,t]=.5 if not t else .5+rho[:,t-1]*(post[:,t-1]-.5)
        a=p[:,t]*l[:,t,1];den=a+(1-p[:,t])*l[:,t,0]
        post[:,t]=a/den
        nll[:,t]=-np.log(den)-norm[:,t]
    if not fit:return nll,np.abs(err-(2*p-1)*shift),np.abs(p-.5)
    for t in range(f.shape[1]-2,-1,-1):
        r=rho[:,t];k=p[:,t+1];b=post[:,t+1]
        post[:,t]=(post[:,t]*.5*((1+r)*b/k+(1-r)*(1-b)/(1-k))).clip(0,1)
    w=np.stack((1-post,post),-1)*o[...,None]
    w*=np.sum(np.exp(ll-np.logaddexp(ll[...,0],ll[...,1])[...,None])/var,axis=-1)
    G=A.reshape(-1,3)
    return G.T@(G*w.sum(-1).reshape(-1,1)),G.T@((w@signs)*err).ravel()

def fit(D,base,kind):
    t=np.array([.025,.05,-.025])
    for _ in range(16):
        G=np.eye(3)*.001;b=np.zeros(3)
        for i in range(0,len(D[0]),2048):
            g,h=calc(tuple(a[i:i+2048] for a in D),base,t,kind,True)
            G+=g;b+=h
        t=np.linalg.solve(G,b)
    return t

def evaluate(D,scene,group,base,params,controls17):
    out={};store={}
    for k,t in params.items():
        totals={}
        for i in range(0,len(scene),2048):
            sl=slice(i,i+2048);d=tuple(a[sl] for a in D)
            _,y,f,o=d;v=o.copy();v[:,:10]=False;old=np.roll(f,1,axis=1)
            scores=calc(d,controls17.get(k,base),t,'iid' if k=='base' or k in controls17 else k)
            switch=(f!=old)&(f>0)&(old>0);switch[:,0]=False
            since=np.arange(f.shape[1])[None,:]-np.maximum.accumulate(np.where(switch,np.arange(f.shape[1])[None,:],-100),axis=1)
            for g,m in {'all':v,'switch':v&switch,'after1_3':v&(since>=1)&(since<=3),'after4_10':v&(since>=4)&(since<=10),'replacement':v&(group[sl,None]==2),'same':v&(group[sl,None]==1),'tail':v&(abs(y)>.6)}.items():
                z=totals.setdefault(g,np.zeros((int(scene.max())+1,4)))
                np.add.at(z,scene[sl],np.stack([m.sum(1),*[(a*m).sum(1) for a in scores]],1))
        store[k]=totals;out[k]={}
        for g,z in totals.items():
            n=int(z[:,0].sum());row=dict(n=n,scenes=int((z[:,0]>0).sum()))
            if n:
                row.update(zip(['nll','mae','confidence'],(z[:,1:].sum(0)/n).tolist()))
                for ref in ('base','carry','episode'):
                    if ref==k or ref not in store:continue
                    ix=z[:,0]>0
                    a=(z[ix,1]-store[ref][g][ix,1])/z[ix,0]
                    r=np.random.default_rng(17)
                    ci=np.quantile(np.concatenate([a[r.integers(len(a),size=(25,len(a)))].mean(1) for _ in range(40)]),[.025,.975]) if len(a)>1 else [None,None]
                    row['scene_nll_minus_'+ref]=[float(a.mean()),*ci]
            out[k][g]=row
    return out

def main():
    from taskflow.filter15 import extract
    from taskflow.common import dump
    p=argparse.ArgumentParser()
    for k in ('data','index','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();D,scene,*_=extract(a.data,a.index,'train')
    r=np.random.default_rng(17);ix=np.argsort(scene+r.random(len(scene)))
    _,start,count=np.unique(scene[ix],return_index=True,return_counts=True)
    sel=ix[np.arange(len(ix))-np.repeat(start,count)<3]
    sample=tuple(v[sel] for v in D);del D
    base=controls(sample)
    controls17={'ar_gauss':controls(sample,True,False),'plain_mix':controls(sample,False,True),'plain_gauss':controls(sample,False,False)}
    params={k:np.zeros(3) for k in ('base',*controls17)}
    for k in ('carry','episode','iid','slow'):
        params[k]=fit(sample,base,k);print(k,params[k],flush=True)
    params['placebo']=params['episode']
    for k in ('hard','soft25','soft50','soft75'):params[k]=params['carry']
    meta=json.loads((a.index/'cohort.json').read_text())
    result=dict(controls={k:[t.tolist() for t in v] for k,v in controls17.items()},index_hash=meta['index_hash'],base=[t.tolist() for t in base],theta={k:t.tolist() for k,t in params.items()},
                note='prequential 1-step, not open-loop; placebo uses future reset counts for schedule only; negative control, not deployable',
                metrics={})
    for sp in ('val',):
        if sp not in meta['splits']:continue
        D,scene,slot,group,*_=extract(a.data,a.index,sp)
        from .state import run
        run(sample,D,scene,a.out.parent)
        result['metrics'][sp]=evaluate(D,scene,group,base,params,controls17);del D
    dump(a.out,result)
if __name__=='__main__':main()
