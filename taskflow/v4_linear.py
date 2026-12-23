"""Small linear V4 pilot on independent source groups. NumPy only.
Fit separately per prespecified stratum. One row per independent source.
Fixed-scale normalized action deltas, compatible physical axes only.
No positivity/causality guarantee, environment learner, or WM coupling.
"""
import numpy as np

def phi(a,degree):
    a=np.atleast_2d(a)
    if degree==1:return a
    if degree!=2:raise ValueError('degree must be 1 or 2')
    return np.column_stack([a,a*a]+[a[:,i]*a[:,j] for i in range(a.shape[1]) for j in range(i+1,a.shape[1])])

def fit(c,a,y,source,degree=1,folds=5,seed=59,floor=.01,min_n=200,penalty=1.):
    c,a,y=[np.asarray(q,float) for q in (c,a,y)]
    n=len(c)
    if not all(q.ndim==2 and len(q)==n and np.isfinite(q).all() for q in [c,a,y]):raise ValueError('arrays must be finite aligned matrices')
    if len(source)!=n or len(set(source))!=n:raise ValueError('one row per independent source required')
    if n<min_n or n<2*folds or folds<2 or floor<0 or penalty<=0:raise ValueError('insufficient data or invalid settings')
    f=np.random.default_rng(seed).permutation(n)%folds
    P=phi(a,degree);target=np.column_stack((P,y));res=np.zeros_like(target)
    for k in range(folds):
        tr=f!=k;te=~tr
        X=np.column_stack([np.ones(n),(c-c[tr].mean(0))/c[tr].std(0).clip(1e-4)])
        reg=penalty*np.eye(X.shape[1]);reg[0,0]=0.
        coeff=np.linalg.solve(X[tr].T@X[tr]+reg,X[tr].T@target[tr])
        res[te]=target[te]-X[te]@coeff
    R=res[:,:P.shape[1]];Y=res[:,P.shape[1]:]
    lam,U=np.linalg.eigh(R.T@R/n);U=U[:,lam>floor]
    G=R@U;W=np.linalg.solve(G.T@G+penalty*np.eye(G.shape[1]),G.T@Y).T@U.T
    return dict(W=W,P=U@U.T,lam=lam,degree=degree,n=n,actions=a,rank=U.shape[1])

def contrast(model,a,b,feasible,*,radius=.08,min_neighbors=10,tol=.1):
    """Caller supplies physical feasibility & local context-specific training support.
    Reject unsupported contrasts, never turn them into zero-effect predictions."""
    a,b=np.asarray(a),np.asarray(b)
    if not all(feasible(x) for x in (a,b)):return None
    if any(np.count_nonzero(np.linalg.norm(model['actions']-x,axis=1)<=radius)<min_neighbors for x in (a,b)):return None
    change=np.diff(phi(np.stack([a,b]),model['degree']),axis=0)[0]
    if np.linalg.norm(change)<1e-10 or np.linalg.norm(change-model['P']@change)>tol*np.linalg.norm(change):return None
    return model['W']@change

def finite_alignment(pairs):
    """Pairs already matched for rules, geometry, role, units and direction.
    Each tuple contains two contrast vectors (or None) and a frozen weight."""
    num=den=0.;n=0
    for i,j,w in pairs:
        if i is None or j is None or w<=0:continue
        num+=w*float(np.square(i-j).sum());den+=w;n+=1
    return (num/den if den else None),n

def demo():
    rng=np.random.default_rng(17);n=1200;c=rng.normal(size=(n,2))
    a=np.c_[.12*c[:,0]+rng.normal(0,.22,n),rng.normal(0,.008,n)]
    y=(.5*c[:,0]+.3*c[:,1]+1.8*a[:,0]+4*a[:,1]+rng.normal(0,.06,n))[:,None]
    m=fit(c,a,y,range(n));feasible=lambda t:np.max(abs(t))<=1.
    val=contrast(m,[-.1,0],[.1,0],feasible)
    lateral=contrast(m,[0.,-.01],[0.,.01],feasible)
    assert m['rank']==1 and lateral is None and abs(val[0]-.36)<.03
    return dict(n=n,rank=m['rank'],eigenvalues=m['lam'].tolist(),supported_estimate=float(val[0]),truth=.36,weak_direction=lateral)
if __name__=='__main__':
    import json
    print(json.dumps(demo(),indent=2))
