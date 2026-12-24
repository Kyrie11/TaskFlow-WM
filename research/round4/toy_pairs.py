"""Summarize both CPU jobs and bootstrap paired differences of their held-out scenes."""
import pandas as pd,numpy as np
import sys
from pathlib import Path
def run(a,b,out):
    rng=np.random.default_rng(517)
    rows=[]
    def get(mode,split):
        src=b if mode in ('shared','context','front_linear') else a
        name='v14_'+mode if mode!='base' else 'v13_velocity_init'
        frames=[]
        for seed in [17,29,43]:
            x=pd.read_csv(src/str(seed)/name/split/'scenes.csv').set_index('sid')
            x=x.drop(columns=['layout','near_ego'])
            frames.append(x.groupby(x.index.str.split(':').str[0]).mean())
        return frames
    for split,metrics in [('toy','response_path_velocity_mae response_path_affected_mae response_path_false_abs response_missed_onset_fraction second_path_mae parallel_abs leader_abs'),('matched/shape_contrast','first_follower_shape_mae response_shape_velocity_mae parallel_shape_false_abs'),('id','ade_m energy_m jerk_abs_mean')]:
        models='base surface_off broadcast local front permuted shared context linear quadratic front_linear'.split()
        data={m:get(m,split) for m in models}
        for m,other in [('front','local'),('local','broadcast'),('local','permuted'),('linear','surface_off'),('linear','shared'),('linear','context'),('quadratic','linear'),('front_linear','linear'),('front_linear','surface_off'),('front_linear','base'),('front_linear','front')]:
            for col in metrics.split():
                z=pd.concat([(i[col]-j[col]) for i,j in zip(data[m],data[other])],axis=1).dropna().values
                n=len(z);seed=z.mean(0)
                byscene=z[rng.integers(n,size=(3000,n))].mean(1)
                lo,hi=np.quantile(byscene.mean(1),[.025,.975])
                l2,h2=np.quantile(byscene[np.arange(3000)[:,None],rng.integers(3,size=(3000,3))].mean(1),[.025,.975])
                rows.append(dict(split=split,metric=col,candidate=m,baseline=other,n=n,delta=z.mean(),lo=lo,hi=hi,cross_lo=l2,cross_hi=h2,s17=seed[0],s29=seed[1],s43=seed[2]))
    pd.DataFrame(rows).to_csv(out/'toy_paired.csv',index=False)
    x=pd.concat([pd.read_csv(out/f'toy_{f}.csv') for f in ['train','extra']])
    x.groupby('mode').mean().drop(columns='seed').to_csv(out/'toy_means.csv')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
