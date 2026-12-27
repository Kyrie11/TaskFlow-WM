"""Prequential held-out tests using measured speed increments only."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from tf20.diagnose import controls
from tf20.state import masks,paired,parts
def design(D,base):
    tr,r=parts(D,base);X,y,f,o=D
    a=tr['c'][...,0]
    prev=np.roll(f,1,axis=1)
    switched=(prev>0)&(f>0)&(prev!=f)&np.roll(o,1,axis=1)
    switched[:,0]=False
    # Exponentially decaying boundary indicator, zero without a prior observed switch.
    gap=np.zeros_like(a)
    for t in range(1,a.shape[1]):
        gap[:,t]=np.where(switched[:,t],1.,.65*gap[:,t-1]*(f[:,t]>0)*o[:,t-1])
    tr['e']=np.stack([gap,gap*X[...,4],gap*X[...,5]],-1)
    return tr,r
def run(train,val,sid,out):
    base=controls(train)
    X,y=design(train,base);V,q=design(val,base)
    def mask(t):
        m=t[3].copy();m[:,:10]=False;return m
    m=mask(train);v=mask(val)
    groups=dict(all=v,**masks(val[2],val[3]))
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    est={};rows=[];innov=[]
    for name in ['b','bz','bx','bzx','bzxc','bzxe']:
        # Small fixed ridge and constant residual scale estimated on training data only.
        a=np.concatenate([X[k][m] for k in name],-1).astype(float)
        b=np.concatenate([V[k] for k in name],-1)
        beta=np.linalg.solve(a.T@a+.1*np.eye(a.shape[1]),a.T@y[m])
        var=max(float(np.mean((y[m]-a@beta)**2)),1e-8)
        e=q-b@beta
        est[name]=e
        good=v[:,1:]&v[:,:-1]
        innov.append([name,var,e[v].mean(),np.mean(abs(e[v])<=1.645*np.sqrt(var)),
                      np.corrcoef(e[:,1:][good],e[:,:-1][good])[0,1],
                      np.corrcoef(abs(e[:,1:][good]),abs(e[:,:-1][good]))[0,1]])
        if name in ('bzxc','bzxe'):
            # Hold the base fixed and fit only a three-feature correction to the residual.
            U=X[name[-1]][m].astype(float);w=np.linalg.solve(U.T@U+np.eye(3)*.1,U.T@frozen)
            est[name+'_increment']=est['bzx']-V[name[-1]]@w
        if name=='bzx':frozen=y[m]-a@beta
    for arm,res in est.items():
        for g,z in groups.items():
            rows.append([arm,g,*paired(abs(res)-abs(est['bzx']),z,sid)])
    pd.DataFrame(rows,columns='arm group observations scenes delta lo hi'.split()).to_csv(out/'memory21.csv',index=False)
    pd.DataFrame(innov,columns='arm train_var bias coverage90 lag1 abs_lag1'.split()).to_csv(out/'innovation21.csv',index=False)
if __name__=='__main__':
    from taskflow.filter15 import extract
    import os
    d=Path(os.environ['TF_HOME']);args=(d/'data/womd_v11_matched',d/'runs/index15')
    D,scene,*_=extract(*args,'train')
    ix=np.argsort(scene+np.random.default_rng(17).random(len(scene)))
    _,start,n=np.unique(scene[ix],return_index=True,return_counts=True)
    j=ix[np.arange(len(ix))-np.repeat(start,n)<3]
    train=tuple(a[j] for a in D);del D
    V,s,*_=extract(*args,'val');run(train,V,s,d/'runs/round21/state')
