"""Additional paired controls for delay vs scale vs burn-in."""
from pathlib import Path
import sys,pandas as pd,numpy as np
def run(out):
    rng=np.random.default_rng(127)
    rows=[]
    for lag in [0,3]:
        t=pd.concat([pd.read_csv(out/sub/'stress_scenes.csv') for sub in [f'control{lag}',f'frozen{lag}','lag0' if lag==0 else '.']])
        for key in ['path','matched']:
            d=t[(t.tag=='matched') if key=='matched' else (t.tag!='matched')]
            def get(m,c='mae'):return d[d['mode']==m].groupby(['sid','seed'])[c].mean().unstack().values
            v=get('fixed_lag3')
            for ref in ['v14_front_linear','v14_context','gain','burnin','zero']:
                x=get(ref) if ref!='zero' else get('fixed_lag3','zero')
                z=v-x;assert z.shape==(64,3)
                tmp=z[rng.integers(64,size=(3000,64))].mean(1)
                lo,hi=np.quantile(tmp.mean(1),[.025,.975])
                l,h=np.quantile(tmp[np.arange(3000)[:,None],rng.integers(3,size=(3000,3))].mean(1),[.025,.975])
                rows.append(dict(lag=lag,group=key,baseline=ref,fixed_lag3=v.mean(),base=x.mean(),delta=z.mean(),scene_lo=lo,scene_hi=hi,cross_lo=l,cross_hi=h,d17=z[:,0].mean(),d29=z[:,1].mean(),d43=z[:,2].mean()))
    pd.DataFrame(rows).to_csv(out/'frozen_pairs.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]))
