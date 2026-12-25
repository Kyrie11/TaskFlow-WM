"""Restricted unsupervised emission model. No trajectory generation, task
labels or post-window outcomes in fitting. px[:,10] uses y through 9 only."""
import argparse,json
from pathlib import Path
import numpy as np
from .common import dump,manifest_hash
from .episodes15 import check_source
from .data import Scenes

KINDS=('direct','iid','sticky80','sticky98','ignore_id')
def extract(data,index,sp):
    ds=Scenes(data,sp)
    with np.load(Path(index)/(sp+'.npz'),allow_pickle=False) as z:
        ids=z['ids'];sid=z['sid'];front=z['series'][:,:30];group=z['group']
    B=len(ds);N=ids.shape[1]
    if len(ids)!=B:raise ValueError('length')
    parts=[]
    for i in range(B):
        it=ds[i]
        if not (it['sid']==sid[i] and np.array_equal(it['ids'],ids[i])):raise ValueError('order')
        x=it['x'][:31];v=it['valid'][:31]
        # All visible non-Ego slots at t10, independent of future retention.
        j=np.flatnonzero(v[10])[1:]
        f=front[i][:,j];t=np.arange(30)[:,None];k=np.maximum(f-1,0)
        s=x[:-1,j,3];a=x[:-1,j,4]
        dv=x[t,k,3]-s
        gap=np.linalg.norm(x[t,k,:2]-x[:-1,j,:2],axis=-1)
        X=np.stack([np.ones_like(s),s/20,a/5,(f>0)*1.,(f>0)*dv/10,(f>0)*gap/50],-1)
        parts.append((np.full_like(j,i),j,f.T,X.transpose(1,0,2).astype('f4'),np.diff(x[:,j,3],axis=0).T,(v[:-1,j]&v[1:,j]).T))
    scene,slot,f,X,y,obs=map(np.concatenate,zip(*parts))
    return (X,y,f,obs),scene,slot,group[scene,slot],sid,ids

def infer(D,kind,beta,sd,smooth=False):
    X,y,f,obs=D
    # shared base + a state-dependent term, not two unconstrained experts
    b=X[...,:3]@beta[:3];d=X[...,3:]@beta[3:]
    if kind=='direct':b=b+d;d=d*0.
    mu=np.stack([b,b+d],-1)
    lp=np.where(obs[...,None],-.5*((y[...,None]-mu)/sd)**2-np.log(sd*np.sqrt(2*np.pi)),0.)
    mx=lp.max(-1);lik=np.exp(lp-mx[...,None])
    rho={'sticky80':.8,'sticky98':.98,'ignore_id':.98}.get(kind,0.)
    carry=(f[:,1:]>0)&(f[:,:-1]>0)
    if kind!='ignore_id':carry&=f[:,1:]==f[:,:-1]
    R=rho*carry
    p=np.empty_like(b);post=np.empty_like(p);score=np.empty_like(p)
    for t in range(f.shape[1]):
        p[:,t]=.5*(f[:,t]>0)
        if t:p[:,t]+=R[:,t-1]*(post[:,t-1]-.5)
        u=p[:,t]*lik[:,t,1]
        z=(u+(1-p[:,t])*lik[:,t,0]).clip(1e-250)
        post[:,t]=u/z
        score[:,t]=-(mx[:,t]+np.log(z))
    if smooth:
        for t in range(f.shape[1]-2,-1,-1):
            den=p[:,t+1];k=post[:,t];r=R[:,t]
            ratio=post[:,t+1]/den.clip(1e-250)
            back=(1-post[:,t+1])/(1-den).clip(1e-250)
            post[:,t]=np.where(r==0,k,k*(.5*(1+r)*ratio+.5*(1-r)*back)).clip(0,1)
    return p,post,score

def fit(D,kind,steps):
    X,y,f,obs=D
    A=X.astype(float).reshape(-1,6);w=obs.ravel().astype(float);v=y.ravel()
    beta=np.zeros(6);sd=.2
    for k in range(steps):
        post=infer(D,kind,beta,sd,True)[1].ravel() if kind!='direct' else np.ones_like(w)
        G=A.T@(A*(w*post)[:,None]);rhs=A.T@(w*post*v)
        G[:3,:3]=A[:,:3].T@(A[:,:3]*w[:,None]);rhs[:3]=A[:,:3].T@(w*v)
        beta=np.linalg.solve(G+.001*np.eye(6),rhs)
        u=v-A[:,:3]@beta[:3];r=A[:,3:]@beta[3:]
        sd=float(np.sqrt(np.average((1-post)*u*u+post*(u-r)**2,weights=w)).clip(.005))
        if kind=='direct':break
    return beta,sd

def evaluate(D,group,kind,theta):
    X,y,f,obs=D
    prior=np.zeros(len(f),'f4');score=[]
    for i in range(0,len(f),4096):
        p,_,s=infer(tuple(z[i:i+4096] for z in D),kind,*theta)
        score.append(s[:,10:]);prior[i:i+len(p)]=p[:,10]
    nll=np.concatenate(score)
    m=obs[:,10:]
    prev=f[:,9:-1];new=f[:,10:]
    masks=dict(all=m,front=m&(new>0),same=m&(group==1)[:,None],replacement=m&(group==2)[:,None],
               reacquired=m&(group==3)[:,None],switch_tick=m&(new>0)&(prev>0)&(new!=prev))
    result={k:dict(n=int(v.sum()),nll=float(nll[v].mean()) if v.any() else None) for k,v in masks.items()}
    active=f[:,10]>0
    result['prior_mean_sd']=[float(fn(prior[active])) for fn in (np.mean,np.std)] if active.any() else []
    return result,prior

def run(a):
    m=check_source(a.data)
    meta=json.loads((Path(a.index)/'cohort.json').read_text())
    if manifest_hash(a.data)!=meta['data_sha']:raise ValueError('index')
    root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
    D,scene,*_=extract(a.data,a.index,'train')
    # Per-scene cap for EM only; selection uses slot availability at anchor.
    rng=np.random.default_rng(17);ix=np.argsort(scene+rng.random(len(scene)))
    _,starts,counts=np.unique(scene[ix],return_index=True,return_counts=True)
    sel=ix[np.arange(len(ix))-np.repeat(starts,counts)<a.cap]
    sample=tuple(v[sel] for v in D)
    params={k:fit(sample,k,a.steps) for k in KINDS}
    del D
    report=dict(index_hash=meta['index_hash'],data_sha=meta['data_sha'],actors_fit=len(sel),
                models={k:[b.tolist(),sd] for k,(b,sd) in params.items()},metrics={})
    for sp in ['val','train']+[k for k in m['splits'] if k not in ('val','train') and m['splits'][k]]:
        data,scene,slot,group,sid,ids=extract(a.data,a.index,sp)
        scores=report['metrics'][sp]={};priors={}
        for k in KINDS:scores[k],priors[k]=evaluate(data,group,k,params[k])
        if sp=='val':
            selected=min(['iid','sticky80','sticky98'],key=lambda k:scores[k]['all']['nll'])
            report['selected_filter']=selected
        prior=np.zeros_like(ids,dtype='f4');prior[scene,slot]=priors[selected]
        np.savez_compressed(root/(sp+'.npz'),sid=sid,ids=ids,prior=prior)
        print(sp,selected,scores[selected]['all'],flush=True)
        del data
    dump(root/'discovery.json',report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','index','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--steps',type=int,default=12);p.add_argument('--cap',type=int,default=3)
    run(p.parse_args())
