"""Independent history-only competing-outcome diagnostic. No futures in covariates."""
import json,argparse
from pathlib import Path
import numpy as np,pandas as pd
from .report import boot

def observations(x,v,f):
    ids=np.flatnonzero((f[10]>0)&(f[8:11]==f[10]).all(0)&v[10])
    ids=ids[ids!=0]
    if not len(ids):return
    old=f[10,ids]-1
    s=f[10:30,ids]
    good=(v[10:30,ids]&v[10:30,old]&(s>=0)).cumprod(0).astype(bool)
    win=np.lib.stride_tricks.sliding_window_view(s,3,axis=0)
    event=(win==win[:,:,:1]).all(2)&(win[:,:,0]!=s[0])&good[2:]
    ok=event.any(0)|good[-1];i=event.argmax(0)+2
    y=np.where(event.any(0),1+(s[i,np.arange(len(i))]>0).astype(int),0)
    # old visibility required through confirmation only. Labels never condition features.
    a=x[10];h=a[ids,2];t=np.stack([np.cos(h),np.sin(h)],-1)
    p=np.stack([-np.sin(h),np.cos(h)],-1)
    def project(j,b):return ((x[j,None,:,:2]-x[j,ids,None,:2])*b[:,None]).sum(-1)
    u=project(10,t);l=project(10,p);l0=project(6,p)
    seen=v[6:11,ids].all(0)[:,None]&v[6:11].all(0)[None,:]
    inward=np.where(seen,(abs(l0)-abs(l))/.4,0)
    align=np.cos(a[None,:,2]-h[:,None])
    eligible=(u>0)&(u<65)&(abs(l)<6)&(align>.5)&v[10,None,:]
    r=np.arange(len(ids));eligible[r,old]=False
    j=np.where(eligible,u+3*abs(l),np.inf).argmin(1);has=eligible.any(1)
    own=np.stack([a[ids,3]/20,a[ids,4]/5,a[ids,5]*10],1)
    gap=u[r,old];dv=a[old,3]-a[ids,3]
    current=np.stack([gap/40,dv/10,abs(l[r,old])/5,align[r,old],inward[r,old]/5],1)
    entrant=np.stack([has,eligible.sum(1)/5,(gap-u[r,j])/30,abs(l[r,j])/5,inward[r,j]/5,(a[j,3]-a[ids,3])/10],1)*has[:,None]
    execution=np.stack([np.maximum(0,2+1.2*a[ids,3]+4-gap-dv)/10,
        np.where(v[6:11,ids].all(0),(a[ids,3]-x[6,ids,3])/3,0),
        (f[:11,ids]==f[10,ids]).mean(0)],1)
    return np.hstack([own,current,entrant,execution]).clip(-5,5)[ok],y[ok],int((~ok).sum())

def collect(data,index,sp):
    from taskflow.data import Scenes
    ds=Scenes(data,sp)
    with np.load(index/(sp+'.npz'),allow_pickle=False) as z:sid,ids,series=z['sid'],z['ids'],z['series']
    rows=[];lost=0
    for i in range(len(ds)):
        b=ds[i]
        if b['sid']!=sid[i] or not np.array_equal(ids[i],b['ids']):raise ValueError('join')
        q=observations(b['x'],b['valid'],series[i])
        if q is None:continue
        a,y,c=q;lost+=c
        rows.append((a,y,np.full(len(y),i)))
    return (*map(np.concatenate,zip(*rows)),lost)

def prob(x):
    e=np.exp(x-x.max(1,keepdims=True));return e/e.sum(1,keepdims=True)
def train(X,Y,x):
    # Multinomial ridge with third category as reference. Newton solve, fixed regularization.
    d=X.shape[1];w=np.zeros((d,2))
    for _ in range(20):
        p=prob(np.c_[X@w,np.zeros(len(X))])[:,:2]
        g=X.T@(p-Y[:,:2])+w
        H=np.block([[X.T@(X*(p[:,i]*((i==j)-p[:,j]))[:,None]) for j in range(2)] for i in range(2)])
        change=np.linalg.solve(H+np.eye(2*d),g.T.ravel()).reshape(2,d).T
        w-=change/max(1,abs(change).max()/2)
        if abs(change).max()<1.e-7:break
    return prob(np.c_[x@w,np.zeros(len(x))])
def main():
    p=argparse.ArgumentParser()
    for k in ('data','index','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    X,y,_,c=collect(a.data,a.index,'train');v,t,s,n=collect(a.data,a.index,'val')
    print('train / val counts keep, open, replacement / censored',np.bincount(y),np.bincount(t),c,n)
    x=(v-X.mean(0))/X.std(0).clip(.03);X=(X-X.mean(0))/X.std(0).clip(.03)
    arms={'own':range(3),'old':range(8),'entrant':range(14),'all':range(17),'no_old':[*range(3),*range(8,14)]}
    score={};rows=[]
    for k,ix in arms.items():
        q=train(np.c_[np.ones(len(X)),X[:,ix]],np.eye(3)[y],np.c_[np.ones(len(x)),x[:,ix]])
        err=(q-np.eye(3)[t])**2
        score[k]=pd.DataFrame(np.c_[err.sum(1),err,q,np.eye(3)[t]],columns='joint keep open new p0 p1 p2 f0 f1 f2'.split()).groupby(s).mean()
        for m in score[k]:
            for ref in ['own','old','entrant']:
                if ref not in score:continue
                diff=(score[k][m]-score[ref][m]).values
                rows.append([k,ref,m,len(diff),len(t),n,score[k][m].mean(),diff.mean(),*boot(diff)])
    pd.DataFrame(rows,columns='arm ref metric scenes observed censored mean delta lo hi'.split()).to_csv(a.out/'release20.csv',index=False)
if __name__=='__main__':main()
