"""Controlled two-reference system identification. Observed covariates, scalar
response. Synthetic, no road geometry or real human intent. NumPy only.
"""
import numpy as np

def simulate(seed,n=256,h=50,change=.05,gain=1.,shuffle=False):
    rng=np.random.default_rng(seed)
    # Autocorrelated standardized clearance / relative-speed signals.
    x=rng.normal(size=(n,h,2,2))
    for t in range(1,h):x[:,t]=.86*x[:,t-1]+np.sqrt(1-.86**2)*x[:,t]
    switch=rng.random((n,h))<change;switch[:,0]=rng.random(n)<.5
    true=switch.cumsum(1)%2
    y=(x@np.array([.45,.68]))[np.arange(n)[:,None],np.arange(h),true]*gain+rng.normal(0,.65,(n,h))
    # Simulate losing persistent identities after candidate reordering.
    if shuffle:x=np.where((rng.random((n,h))<.5)[...,None,None],x[:,:,::-1],x)
    return x,y,true

def infer(x,y,w,sd,p):
    mu=x@w
    transition=np.array([[1-p,p],[p,1-p]])
    logl=-.5*((y[...,None]-mu)/sd)**2-np.log(sd*np.sqrt(2*np.pi))
    mx=logl.max(-1,keepdims=True); l=np.exp(logl-mx)
    prior=np.empty_like(mu);post=np.empty_like(mu);prior[:,0]=.5
    logscore=np.empty_like(y)
    norm=lambda v:v/v.sum(-1,keepdims=True).clip(1e-250)
    for t in range(y.shape[1]):
        u=prior[:,t]*l[:,t];post[:,t]=norm(u)
        logscore[:,t]=mx[:,t,0]+np.log(u.sum(-1).clip(1e-250))
        if t+1<y.shape[1]:prior[:,t+1]=post[:,t]@transition
    smooth=post.copy();events=np.empty_like(y[:,1:])
    for t in reversed(range(y.shape[1]-1)):
        ratio=smooth[:,t+1]/prior[:,t+1].clip(1e-250)
        joint=post[:,t,:,None]*transition*ratio[:,None,:]
        smooth[:,t]=norm(joint.sum(-1))
        events[:,t]=joint[:,0,1]+joint[:,1,0]
    return prior,post,smooth,events,logscore

def train(x,y,kind,iters=30):
    # Only x and y are available during EM. The number of resources and
    # linear emission family are specified. No task/transition labels.
    w=np.linalg.lstsq(x.mean(2).reshape(-1,2),y.flatten(),rcond=None)[0]
    sd=1.;p={'iid':.5,'fixed':0.,'learn':.12}[kind]
    for _ in range(iters):
        _,_,z,changes,_=infer(x,y,w,sd,p)
        G=x.reshape(-1,2);wt=z.reshape(-1,1)
        w=np.linalg.solve(G.T@(G*wt)+1e-6*np.eye(2),G.T@(wt[:,0]*np.repeat(y.ravel(),2)))
        sd=float(np.sqrt((z*(y[...,None]-x@w)**2).sum()/y.size).clip(.05))
        if kind=='learn':p=float(changes.mean().clip(.0001,.9999))
    return w,sd,p

def boundary(a,b,tol=2):
    # One-to-one tolerance matching, excluding both censored edges.
    hit=pred=true=0
    for x,y in zip(a,b):
        i=list(np.flatnonzero(np.diff(x)));j=list(np.flatnonzero(np.diff(y)))
        pred+=len(i);true+=len(j)
        while i and j:
            if i[0]<j[0]-tol:i.pop(0)
            elif j[0]<i[0]-tol:j.pop(0)
            else:i.pop(0);j.pop(0);hit+=1
    return 2*hit/max(pred+true,1),pred/len(a),true/len(a)

def run(seed,scenario):
    opt=dict(persistent={},iid=dict(change=.5),weak=dict(gain=.2),unobservable=dict(gain=0),untracked=dict(shuffle=True))[scenario]
    x,y,_=simulate(seed,384,**opt)
    a,b,z=simulate(seed+1000,256,**opt)
    for kind in ['iid','fixed','learn']:
        w,sd,p=train(x,y,kind)
        before,after,sm,_,score=infer(a,b,w,sd,p)
        f1,nf,nt=boundary(sm.argmax(-1),z)
        yield dict(seed=seed,scenario=scenario,kind=kind,p_switch=p,weight_1=w[0],weight_2=w[1],sd=sd,
                   online_nll=-score.mean(),pre_brier=((before[...,1]-z)**2).mean(),
                   pre_acc=(before.argmax(-1)==z).mean(),post_acc=(after.argmax(-1)==z).mean(),
                   offline_acc=(sm.argmax(-1)==z).mean(),boundary_f1=f1,n_switch=nf,true_switch=nt)
if __name__=='__main__':
    import csv,sys
    rows=[q for s in (17,29,43) for k in ('persistent','iid','weak','unobservable','untracked') for q in run(s,k)]
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
