"""Paired rank reversal, identical observations before the first fork."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from stress import truth,prefix
from taskflow.profile_v13 import matched_pair

def run(root):
    bounds=[]
    for j in range(64):
        d=prefix(j)
        def paths(k):
            branch=[truth(d,20,1017+j,a,k) for a in [-2.,2.,*matched_pair()]]
            return np.stack([y[1,:,1:5,3]-y[2,:,1:5,3] for y,_ in branch]),np.array([u for y,u in branch])
        a,u=paths(0);b,w=paths(3)
        assert np.array_equal(u,w)
        delta=a-b
        bounds.append([.5*abs(delta[:2]).mean(),.5*abs(delta[3]-delta[2]).mean()])
    rng=np.random.default_rng(314);ans=[]
    read=lambda p:pd.read_csv(p/'stress_scenes.csv')
    D={0:read(root/'lag0'),3:read(root)}
    for tag in ['path','matched']:
        for v in ('v14_front_linear','v14_linear','v14_quadratic','v14_context','frozen_off','v14_surface_off'):
            for base in ['v14_context','frozen_off','zero']:
                if v==base:continue
                def diff(k):
                    d=D[k];d=d[(d.tag=='matched') if tag=='matched' else (d.tag!='matched')]
                    def get(mode,col='mae'):
                        return d[d['mode']==mode].groupby(['sid','seed'])[col].mean().unstack().values
                    return get(v)-(get(v,'zero') if base=='zero' else get(base))
                q,r=diff(0),diff(3)
                for lab,z in [('lag0',q),('lag3',r),('interaction',r-q)]:
                    sims=z[rng.integers(len(z),size=(3000,len(z)))].mean(1)
                    lo,hi=np.quantile(sims.mean(1),[.025,.975])
                    l2,h2=np.quantile(sims[np.arange(3000)[:,None],rng.integers(3,size=(3000,3))].mean(1),[.025,.975])
                    ans.append(dict(tag=tag,contrast=lab,candidate=v,baseline=base,delta=z.mean(),scene_lo=lo,scene_hi=hi,cross_lo=l2,cross_hi=h2,s17=z[:,0].mean(),s29=z[:,1].mean(),s43=z[:,2].mean()))
    pd.DataFrame(ans).to_csv(root/'lag_pairs.csv',index=False)
    pd.DataFrame(bounds,columns=['path','matched']).to_csv(root/'lag_bounds.csv',index_label='sid')
    print(np.mean(bounds,axis=0))
if __name__=='__main__':run(Path(sys.argv[1]))
