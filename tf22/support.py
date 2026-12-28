"""Exploratory logged longitudinal local projection. No simulated trajectories.
5-fold out-of-scene nuisance fits. Past geometry defines all masks except observation availability.
"""
from pathlib import Path
import hashlib
import numpy as np,pandas as pd
from tf20.report import boot
from .common import HOME,R

def collect(sp):
    from taskflow.data import Scenes
    ds=Scenes(HOME/'data/womd_v11_matched',sp)
    with np.load(R/'index15'/(sp+'.npz'),allow_pickle=False) as z:
        sid,ids,anchor=z['sid'],z['ids'],z['anchor']
    assert len(ds)==len(sid)
    out=[]
    for i in range(len(ds)):
        b=ds[i];x=b['x'];valid=b['valid'];assert sid[i]==b['sid'] and np.array_equal(ids[i],b['ids'])
        if not valid[6:17,0].all():continue
        e=x[10,0];ve=e[3];ae=e[4]
        # Same acceleration endpoint bounds as inverse_target. Curvature is not treated here.
        raw=20*(x[11,0,3]-ve)-ae
        action=float(np.clip(raw,max(-6.,ae-1.),min(4.,ae+1.)))
        for j in np.flatnonzero((anchor[i]==1)&valid[6:17].all(0)&(x[10,:,3]>1)):
            if j==0:continue
            a=x[10,j];h=a[2];v=a[3]
            c=np.cos(e[2]-h);s=abs(np.sin(e[2]-h))
            gap=(e[:2]-a[:2])@np.array([np.cos(h),np.sin(h)])-.5*(b['size'][j,0]+c*b['size'][0,0]+s*b['size'][0,1])
            d=c*ve-v;m=gap-2-1.2*v
            # Difference of measured-kinematics slack features across .5 and 1 s.
            pressure=sum(max(0.,-m-d*u)/20. for u in (.5,1.))
            ctx=[1.,v/20.,a[4]/5.,ve/20.,ae/5.,m/20.,d/10.,pressure,c,s,(v-x[6,j,3])/3.,(ve-x[6,0,3])/3.,a[5]*10.,e[5]*10.]
            # Change immediately within first tick as a diagnostic of anticipation/confounding.
            target=[action,x[11,j,3]-v,x[16,j,3]-x[11,j,3]]
            key=hashlib.sha256(('fold22|'+str(sid[i])).encode()).hexdigest()
            out.append([int(key[:8],16)%5,i,int(m+d<0),float(abs(raw-action)>.25),*target,*ctx])
    a=np.asarray(out,float)
    assert np.isfinite(a).all() and len(a)
    return a

def fit(x,y,ridge=1.):
    return np.linalg.solve(x.T@x+ridge*np.eye(x.shape[1]),x.T@y)
def evaluate(tr,va,out):
    X=tr[:,7:];Y=tr[:,4:7];V=va[:,7:];a=va[:,4]
    res=np.zeros_like(Y)
    for j in range(5):
        held=tr[:,0]==j;assert held.any()
        res[held]=Y[held]-X[held]@fit(X[~held],Y[~held])
    pred=V@fit(X,Y)
    rows=[]
    # Support in projected acceleration, not proof of joint action positivity.
    for tight in (0,1):
        k=tr[:,2]==tight
        if k.sum()<60:continue
        lo,hi=np.quantile(Y[k,0],[.05,.95]);var=np.var(res[k,0]);sel=va[:,2]==tight
        eligible=sel&(a>=lo)&(a<=hi)&(var>=.01)
        def basis(M):
            return np.column_stack([np.ones(len(M)),np.clip(M[:,7],0,2),np.clip(M[:,6],-2,2)])
        for iy,tag in [(1,'same_tick'),(2,'next_0.5s')]:
            for n in [1,3]:
                w=fit(res[k,0:1]*basis(X[k])[:,:n],res[k,iy])
                delta=(basis(V)[:,:n]@w)*(a-pred[:,0])
                e=va[:,4+iy]-pred[:,iy]
                d=(e-delta)**2-e**2
                z=pd.Series(d[eligible],index=va[eligible,1]).groupby(level=0).mean()
                rows.append([tight,tag,n,k.sum(),sel.sum(),eligible.sum(),len(z),lo,hi,var,tr[k,3].mean(),
                             w[0],z.mean(),*boot(z.to_numpy())])
    pd.DataFrame(rows,columns='tight horizon terms train val supported scenes p05 p95 residual_var clipped_fraction intercept_slope delta_mse lo hi'.split()).to_csv(out/'support22.csv',index=False)
if __name__=='__main__':
    out=R/'round22/support';out.mkdir(exist_ok=True,parents=True)
    evaluate(collect('train'),collect('val'),out)
