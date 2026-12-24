"""Known-effect stress test. Three observable context bins, normalized action
increments. One independent sample per group. No WOMD causal interpretation."""
import numpy as np
from pathlib import Path
import sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from taskflow.v4_linear import fit,contrast

def case(s,c,hidden,shift,weak):
    rng=np.random.default_rng(s)
    # Two environments share a declared response direction only when shift=0.
    def train(n,env):
        u=rng.normal(size=n)
        a=np.clip(.085*c+rng.uniform(-.45,.45,n)+hidden*.13*u,-.8,.8)
        k=rng.normal(0,.009 if weak else .22,n).clip(-.8,.8)
        y=.5*c+(1.4+.35*c+env*shift)*a+1.2*a*a+2*k+hidden*.5*u+.25*rng.normal(size=n)
        return np.zeros((n,1)),np.c_[a,k],y[:,None]
    src=train(1200,0);tgt=train(250,1)
    feasible=lambda x:np.max(np.abs(x))<=1
    start=[0.,0.];end=[.25,0.]
    truth=.25*(1.4+.35*c+shift)+1.2*.25**2
    for deg,floor in [(1,.001),(2,.001),(2,0)]:
        pred=[];rank=[];lat=[]
        for a in [src,tgt]:
            r=fit(*a,range(len(a[0])),degree=deg,floor=floor,min_n=200,penalty=.05)
            value=contrast(r,start,end,feasible,radius=.16,min_neighbors=5)
            lateral=contrast(r,[0,0],[0,.01],feasible,radius=.16,min_neighbors=5)
            pred.append(None if value is None else value[0]);rank.append(r['rank'])
            lat.append(None if lateral is None else lateral[0])
        for tag,w in [('target',0),('equal',.5),('source',1)]:
            estimate=None if None in pred else w*pred[0]+(1-w)*pred[1]
            lv=None if None in lat else w*lat[0]+(1-w)*lat[1]
            yield dict(seed=s,cell=c,hidden=hidden,shift=shift,weak=weak,degree=deg,floor=floor,fit=tag,
                       target_rank=rank[1],available=int(estimate is not None),truth=truth,
                       error=None if estimate is None else estimate-truth,abs_error=None if estimate is None else abs(estimate-truth),
                       lateral_abs=None if lv is None else abs(lv-.02))
if __name__=='__main__':
    rows=[q for s in range(30) for c in [-1,0,1] for h,b,w in [(0,0,1),(0,1,1),(1,0,1),(0,0,0)] for q in case(100*s+c+17,c,h,b,w)]
    f=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]));f.writeheader();f.writerows(rows)
