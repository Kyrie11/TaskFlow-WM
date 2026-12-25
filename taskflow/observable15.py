"""WOMD longitudinal observational auxiliary. Scoring is factual. Never
condition on the post-window pointer or claim to identify intervention effects."""
import argparse,json
from pathlib import Path
import numpy as np
from .data import Scenes,stable_hash
from .common import manifest_hash,dump
from .episodes15 import check_source
from .physics import AMIN,AMAX,JMAX

def collect(data,index,sp):
    ds=Scenes(data,sp)
    with np.load(Path(index)/(sp+'.npz'),allow_pickle=False) as z:
        anchor=z['anchor'];sid=z['sid'];ids=z['ids']
    cells={'front':[],'other':[]}
    for i in range(len(ds)):
        it=ds[i]
        if sid[i]!=it['sid'] or not np.array_equal(it['ids'],ids[i]):raise ValueError('join')
        v=it['valid'];x=it['x'].astype(float);a=x[10];e=a[0]
        if not v[5:12,0].all():continue
        d=e[:2]-a[:,:2];dist=np.linalg.norm(d,axis=-1)
        valid=v[5:11].all(0)&(anchor[i]>=0)&(dist<40)
        valid[0]=False
        raw=20*(x[11,0,3]-e[3])-e[4]
        A=np.clip(raw,max(AMIN,e[4]-.1*JMAX),min(AMAX,e[4]+.1*JMAX))-e[4]
        for key,mask in [('front',anchor[i]==1),('other',anchor[i]!=1)]:
            if not (valid&mask).any():continue
            j=np.argmin(np.where(valid&mask,dist,np.inf))
            # No reselection using future retention.
            if not v[11:31,j].all():continue
            h=a[j,2];c=np.cos(h);s=np.sin(h)
            u,w=d[j]@[c,s],d[j]@[-s,c]
            ctx=np.r_[u,w,dist[j],np.cos(h-e[2]),np.sin(h-e[2]),e[3:],a[j,3:],
                      it['size'][[0,j]].ravel(),x[5:10,[0,j],3:5].mean(0).ravel(),
                      e[3]-a[j,3],u/max(1,a[j,3]),float(anchor[i,j]>0)]
            # Other-agent velocity change along its own pre-action heading.
            y=x[[15,20,30],j,3]*np.cos(x[[15,20,30],j,2]-h)-a[j,3]
            cells[key].append((stable_hash(it['sid'])%5,ctx,A,y,abs(raw-A-e[4])))
    return cells

def ridge(x,y,r=10.):
    reg=np.eye(x.shape[1])*r;reg[0,0]=0
    return np.linalg.solve(x.T@x+reg,x.T@y)

def evaluate(cells,k,degree,reliable):
    def pack(sp):
        rows=[v for v in cells[sp][k] if not reliable or v[4]<.25]
        if not rows:return None
        f,x,a,y,_=map(np.asarray,zip(*rows))
        phi=np.stack([a,a*a],1)[:,:degree]
        return f,x,a,np.c_[phi,y]
    def scale(x,tr):return np.c_[np.ones(len(x)),((x-tr.mean(0))/tr.std(0).clip(.01)).clip(-6,6)]
    tr=pack('train')
    if tr is None or len(tr[0])<100:return {'status':'insufficient training scenes','n':0 if tr is None else len(tr[0])}
    f,x,a,t=tr
    r=np.empty_like(t)
    for fold in range(5):
        held=f==fold
        if not held.any():continue
        C=scale(x,x[~held])
        r[held]=t[held]-C[held]@ridge(C[~held],t[~held])
    X=scale(x,x)
    coef=ridge(X,t)
    l,U=np.linalg.eigh(np.atleast_2d(np.cov(r[:,:degree].T)))
    good=l>=max(.0025,.05*l.max())
    P=U[:,good]@U[:,good].T
    lo,hi=np.quantile(a,[.025,.975])
    report=dict(n=len(x),eigenvalues=l.tolist(),rank=int(good.sum()),action_quantile=[float(lo),float(hi)],results={})
    def design(C,R,tag):
        if tag=='conditional':
            C=C[:,[0,1,2,6,9,19]]
        else:C=C[:,:1]
        return (C[...,None]*(R if tag=='full' else R@P)[:,None,:]).reshape(len(C),-1)
    weights={}
    for tag in ('full','projected','conditional'):
        D=design(X,r[:,:degree],tag)
        weights[tag]=np.linalg.solve(D.T@D+np.eye(D.shape[1])*5,D.T@r[:,degree:])
    for sp in cells:
        if sp=='train':continue
        hold=pack(sp)
        if hold is None:continue
        _,xx,aa,tt=hold
        C=scale(xx,x);res=tt-C@coef
        base=res[:,degree:]
        supported=(aa>=lo)&(aa<=hi)
        table=dict(n=len(xx),in_range=int(supported.sum()))
        for sub,m in [('all',np.ones(len(aa),bool)),('in_range',supported)]:
            if not m.any():continue
            stat={'null_mse':np.mean(base[m]**2,0).tolist()}
            for tag,W in weights.items():
                add=design(C,res[:,:degree],tag)@W
                diff=((base-add)**2-base**2)[m]
                stat[tag]=dict(delta_mse=diff.mean(0).tolist(),
                               se=(diff.std(0,ddof=1)/np.sqrt(len(diff))).tolist() if len(diff)>1 else None)
            table[sub]=stat
        report['results'][sp]=table
    return report

def run(a):
    m=check_source(a.data);meta=json.loads((Path(a.index)/'cohort.json').read_text())
    if manifest_hash(a.data)!=meta['data_sha']:raise ValueError('index')
    cells={sp:collect(a.data,a.index,sp) for sp,v in m['splits'].items() if v}
    report=dict(data_sha=meta['data_sha'],index_hash=meta['index_hash'],horizon=[.5,1.,2.],
                caution='Scalar observational check only. Marginal trim is not local overlap. No rollout transfer.')
    for k in ('front','other'):
        for d in (1,2):
            for rel in (False,True):report[f'{k}_d{d}_reliable{int(rel)}']=evaluate(cells,k,d,rel)
    if Path(a.out).exists():raise FileExistsError(a.out)
    dump(a.out,report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','index','out'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
