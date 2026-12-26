"""Prequential diagnostics only. No future inputs to predictors. Fixed-cohort masks are for scoring only."""
from pathlib import Path
import numpy as np,pandas as pd
from .diagnose import history_control,controls
from .discovery import calc,fit
def first_window(f,o):
    # First post-history new ID following three observations of one positive ID.
    # Require the same new ID for 11 inputs and all transitions observed.
    idx=np.arange(10,20)
    sel=np.zeros_like(o)
    for t in idx:
        sel[:,t]=(o[:,t-3:t+11].all(1)&(f[:,t-3:t]==f[:,t-1:t]).all(1)&
                 (f[:,t:t+11]==f[:,t:t+1]).all(1)&(f[:,t]>0)&(f[:,t-1]>0)&(f[:,t]!=f[:,t-1]))
    rows=np.where(sel.any(1))[0]
    return rows,sel[rows].argmax(1)
def masks(f,o):
    i,t=first_window(f,o);d={}
    for g,k in [('at',[0]),('next',range(1,4)),('later',range(4,11))]:
        z=np.zeros_like(o)
        for lag in k:z[i,t+lag]=True
        d[g]=z
    return d
def parts(D,base):
    X,y,f,o=D
    mu=history_control(D)@base[0]
    residual=y-mu
    # Normalize geometry-related terms. Slow proxy ends at transition 5, evaluated from 10.
    slow=(residual[:,:6].clip(-.6,.6)*o[:,:6]).sum(1)/o[:,:6].sum(1).clip(1)
    xi=np.zeros_like(mu);start=np.zeros_like(mu);age=np.zeros_like(mu)
    start[:,0]=X[:,0,5]
    for t in range(1,f.shape[1]):
        xi[:,t]=np.where(o[:,t-1],.7*xi[:,t-1]+.3*residual[:,t-1].clip(-.6,.6),0.)
        same=(f[:,t]>0)&(f[:,t]==f[:,t-1])&o[:,t-1]
        start[:,t]=np.where(same,start[:,t-1],X[:,t,5])
        age[:,t]=np.where(same,(age[:,t-1]+.1).clip(0,1),0.)
    z=slow[:,None]*np.ones_like(mu)
    # c is a proxy for a resource episode, not a ground-truth maneuver.
    return dict(b=history_control(D),z=np.stack([z,z*X[...,3]],-1),
        c=np.stack([age,age*X[...,4],age*(X[...,5]-start)],-1),
        x=np.stack([xi,xi*X[...,3]],-1)),residual
def paired(x,mask,sid):
    ids=np.repeat(sid[:,None],mask.shape[1],1)[mask]
    if len(ids)==0:return [0,0,None,None,None]
    u,ix=np.unique(ids,return_inverse=True)
    v=np.bincount(ix,weights=x[mask])/np.bincount(ix)
    ci=[None,None]
    if len(u)>1:
        rng=np.random.default_rng(19)
        ci=np.quantile(v[rng.integers(len(u),size=(1000,len(u)))].mean(1),[.025,.975])
    return [len(ids),len(u),v.mean(),*ci]
def run(train,val,sid,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    base=controls(train);theta=fit(train,base,'carry')
    X,y,f,o=val;fixed=masks(f,o)
    estimates={k:calc(val,base,theta,k) for k in ['hard','soft25','soft50','soft75','carry','compatible']}
    rows=[]
    for k,e in estimates.items():
        for g,m in fixed.items():
            for j,name in enumerate(['nll','mae']):
                for ref in ['hard','carry']:
                    rows.append([k,ref,g,name,*paired(e[j]-estimates[ref][j],m,sid)])
    pd.DataFrame(rows,columns='arm ref group metric observations scenes delta lo hi'.split()).to_csv(out/'cohort19.csv',index=False)
    tr,r=parts(train,base);te,q=parts(val,base)
    m=train[3].copy();m[:,:10]=False
    estimates={}
    for keys in ['b','bz','bc','bx','bzc','bzx','bcx','bzcx']:
        a=np.concatenate([tr[k][m] for k in keys],1)
        beta=np.linalg.solve(a.T@a+np.eye(a.shape[1])*.1,a.T@r[m])
        estimates[keys]=np.abs(q-np.concatenate([te[k] for k in keys],-1)@beta)
    ok=o.copy();ok[:,:10]=False
    fixed.update(all=ok,change=ok&(f>0)&(np.roll(f,1,1)>0)&(f!=np.roll(f,1,1)))
    rows=[]
    for k,e in estimates.items():
        for ref in ('b','bzx','bcx','bzc'):
            for g,m in fixed.items():rows.append([k,ref,g,*paired(e-estimates[ref],m,sid)])
    pd.DataFrame(rows,columns='arm ref group observations scenes mae_delta lo hi'.split()).to_csv(out/'residual19.csv',index=False)
    # Hold b,z,c,x coefficients fixed. Group at is identically insensitive to c.
    assert not np.any(te['c'][fixed['at']])
    at=0;rows=[]
    for k in 'bzcx':
        n=te[k].shape[-1]
        if k!='b':
            ablated=beta.copy();ablated[at:at+n]=0.
            alt=np.abs(q-np.concatenate([te[j] for j in 'bzcx'],-1)@ablated)
            for name,m in fixed.items():rows.append([k,name,*paired(estimates['bzcx']-alt,m,sid)])
        at+=n
    pd.DataFrame(rows,columns='drop group observations scenes full_minus_drop lo hi'.split()).to_csv(out/'fixed20.csv',index=False)
