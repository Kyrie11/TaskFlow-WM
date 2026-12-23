"""Synthetic structural control for joint resource/role masks. Not WM weights.
Each candidate is a boundary vehicle projected to the same corridor. The
target is an artificial noisy query for a front or rear vehicle, or null.
"""
import numpy as np

def masked(logits,valid):
    z=np.where(valid,logits,-np.inf)
    if not valid.any(-1).all():raise ValueError('Null must be valid')
    v=np.exp(z-z.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)

def data(n,seed):
    rng=np.random.default_rng(seed)
    dx=rng.uniform(-50,50,(n,5));same=rng.random(dx.shape)>.25
    # Desired displacement of a query, independent of the sampled cars.
    query=rng.uniform(-40,40,(n,1));direction=np.sign(query)
    visible=same&(abs(dx)>4.5)
    # Separate physical mask and query relevance.
    target=visible&(np.sign(dx)==direction)
    scores=np.where(target,abs(dx-query),1e3)
    win=scores.argmin(1)
    y=np.where(scores.min(1)<18,2*win+(direction[:,0]<0),10)
    obs=query+rng.normal(0,3,query.shape)
    legal=np.stack((visible&(dx>0),visible&(dx<0)),-1).reshape(n,-1)
    valid=np.c_[legal,np.ones(n,bool)]
    sign=np.tile([1.,-1.],5)[None,:];d=dx.repeat(2,axis=1)
    # Additive baseline: common boundary affinity + shared role score.
    # Joint alternative also sees each boundary-role interaction.
    base=np.stack([np.ones_like(d),-abs(d-obs)/20,-abs(d)/50,sign*np.sign(obs),
                   (d*obs)/2000],axis=-1)
    X=np.concatenate([base,np.stack([sign*np.sign(d),sign*d/50],-1)],axis=-1)
    X=np.pad(X,((0,0),(0,1),(0,0)))
    return X,y,valid

def report(prob,y,valid):
    pred=prob.argmax(-1);conf=prob.max(-1);ok=pred==y
    accuracy=float(ok.mean());ece=0
    for j in range(10):
        m=(np.minimum(9,(conf*10).astype(int))==j)
        if m.any():ece+=m.mean()*abs(conf[m].mean()-ok[m].mean())
    role=lambda a:np.where(a==10,2,a%2)
    f1=np.mean([2*((role(y)==j)&(role(pred)==j)).sum()/max(1,((role(y)==j).sum()+(role(pred)==j).sum())) for j in range(3)])
    return dict(top1=accuracy,invalid_mass=float(prob[~valid].sum()/len(y)),nll=float(-np.log(prob[np.arange(len(y)),y].clip(1e-15)).mean()),ece=float(ece),role_macro_f1=float(f1))

def experiment():
    from scipy.optimize import minimize
    x,y,v=data(5000,59);xt,yt,vt=data(2000,131)
    out={'null_rate':float((yt==10).mean()),'n_test':len(yt)}
    for mask in [False,True]:
        for joint in [False,True]:
            d=7 if joint else 5
            def f(w):
                p=masked(x[:,:,:d]@w,v if mask else np.ones_like(v))
                l=-np.log(p[np.arange(len(y)),y].clip(1e-15)).mean()
                p[np.arange(len(y)),y]-=1
                return l+.0001*(w@w),np.einsum('ij,ijk->k',p,x[:,:,:d])/len(y)+.0002*w
            trained=minimize(f,np.zeros(d),method='L-BFGS-B',jac=True)
            if not trained.success:raise RuntimeError(trained.message)
            p=masked(xt[:,:,:d]@trained.x,vt if mask else np.ones_like(vt))
            out[('masked' if mask else 'dense')+('_joint' if joint else '_additive')]=report(p,yt,vt)
    return out
if __name__=='__main__':
    import json
    print(json.dumps(experiment(),indent=2))
