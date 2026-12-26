"""Type-preserving rank permutation. Never substitute a negative for a positive."""
import numpy as np

def permuted(z):
    y=z['target'];c=z['candidates'];a=z['anchor']
    n=(c>0).sum(-1)
    rank=(c==y[...,None]).argmax(-1)
    strata=n*12+(a>0)*4+np.digitize(z['speed'],[1,6,14])
    rng=np.random.default_rng(1716)
    p=y.copy()
    for k in np.unique(strata[y>0]):
        i,j=np.where((y>0)&(strata==k))
        p[i,j]=c[i,j,rng.permutation(rank[i,j])]
    assert np.array_equal(p>0,y>0)
    return p
