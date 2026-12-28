"""One-step prequential residual diagnostics. Train-scene calibration only."""
import hashlib,numpy as np,pandas as pd
from .common import R,HOME
from tf21.innovation import design
from tf20.diagnose import controls
from tf20.state import paired,masks
def run():
    from taskflow.filter15 import extract
    args=[HOME/'data/womd_v11_matched',R/'index15']
    train,ids,_,_,sid,*_=extract(*args,'train')
    order=np.argsort(ids+np.random.default_rng(17).random(len(ids)))
    _,start,n=np.unique(ids[order],return_index=True,return_counts=True)
    j=order[np.arange(len(order))-np.repeat(start,n)<3]
    cal=np.array([int(hashlib.sha256(('cal22|'+str(x)).encode()).hexdigest()[:8],16)%5==0 for x in sid])[ids[j]]
    A=tuple(x[j[~cal]] for x in train);C=tuple(x[j[cal]] for x in train);del train
    V,vi,*_=extract(*args,'val')
    base=controls(A)
    def data(D):
        x,y=design(D,base)
        m=D[3].copy();m[:,:10]=False
        return np.concatenate([x[k] for k in 'bzx'],-1),y,m,x['e']
    a,c,v=[data(d) for d in (A,C,V)]
    def ridge(x,y,m):
        q=x[m].astype(float)
        return np.linalg.solve(q.T@q+.1*np.eye(q.shape[1]),q.T@y[m])
    beta=ridge(*a[:3])
    gamma=ridge(a[3],a[1]-a[0]@beta,a[2])
    def resid(d):return d[1]-d[0]@beta-d[3]@gamma
    # Fit an AR correction on training scenes only. No residual from the current tick enters its own prediction.
    def lag(x,m):return np.pad(np.where(m[:,:-1],x[:,:-1],0),((0,0),(1,0)))
    def features(d):
        e=resid(d);p=lag(e,d[2])
        return np.stack([p.clip(-1,1),lag(p,d[2]).clip(-1,1)],-1)
    coef=ridge(features(a),resid(a),a[2])
    def ar(d):return resid(d)-features(d)@coef
    def scale(d):
        e=np.abs(ar(d));u=np.zeros_like(e)
        for i in range(1,e.shape[1]):u[:,i]=np.where(d[2][:,i-1],.6*u[:,i-1]+.4*e[:,i-1].clip(0,2),0)
        return u
    limits=np.quantile(scale(a)[a[2]],[.5,.8,.95])
    def bucket(d):return np.searchsorted(limits,scale(d),side='left')
    out=R/'round22/state';out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for name,f,local in [('pulse',resid,False),('ar',ar,False),('ar_scale',ar,True)]:
        z=f(c);e=f(v);mask=v[2]
        ix=bucket(c);j=bucket(v)
        widths=[]
        for i in range(4):
            m=c[2]&(ix==i)
            widths.append(np.quantile(abs(z[m if local and m.sum()>=100 else c[2]]),.90))
        w=np.array(widths)[j]
        norm=e/np.maximum(w,.001)
        for g,m in dict(all=mask,**masks(V[2],V[3]),volatile=mask&(j==3)).items():
            count,nscene,delta,lo,hi=paired(abs(e)-abs(resid(v)),m,vi)
            if not count:continue
            both=m[:,1:]&mask[:,:-1]
            def corr(x):
                if both.sum()<10:return np.nan
                return np.corrcoef(x[:,1:][both],x[:,:-1][both])[0,1]
            score=2*w+20*np.maximum(abs(e)-w,0)
            rows.append([name,g,count,nscene,delta,lo,hi,abs(e[m]).mean(),(abs(e[m])<=w[m]).mean(),w[m].mean(),score[m].mean(),corr(norm),corr(abs(norm))])
    pd.DataFrame(rows,columns='arm group obs scenes delta_mae lo hi mae coverage90 halfwidth interval_score lag1 abs_lag1'.split()).to_csv(out/'noise22.csv',index=False)
if __name__=='__main__':run()
