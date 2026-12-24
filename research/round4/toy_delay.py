"""Extra training for 3 time controls. Record paired comparisons to saved models."""
from pathlib import Path
import argparse,os,csv,json
from concurrent.futures import ProcessPoolExecutor
from toy_train import fit
from taskflow.synthetic import item
from taskflow.data import Writer
from stress import run
import pandas as pd
import numpy as np
def evaluate(main,root,out):
    rng=np.random.default_rng(119)
    lines=[]
    for lag in [0,3]:
        frames=[out/('lag0' if lag==0 else '.')/'stress_scenes.csv',out/f'time{lag}'/'stress_scenes.csv']
        both=pd.concat([pd.read_csv(f) for f in frames])
        for cond in ['matched','path']:
            d=both[(both.tag=='matched') if cond=='matched' else (both.tag!='matched')]
            def get(mode):
                return d[d['mode']==mode].groupby(['sid','seed']).mae.mean().unstack()
            for mode in ['front_lag3','front_avg','front_mix']:
                y=get('v14_'+mode)
                for ref in ['context','front_linear','front_avg']:
                    if mode==ref:continue
                    r=get('v14_'+ref);z=(y-r).values
                    assert z.shape==(64,3) and np.isfinite(z).all()
                    samp=z[rng.integers(64,size=(3000,64))].mean(1)
                    lo,hi=np.quantile(samp.mean(1),[.025,.975])
                    l,h=np.quantile(samp[np.arange(3000)[:,None],rng.integers(3,size=(3000,3))].mean(1),[.025,.975])
                    lines.append(dict(lag=lag,group=cond,mode=mode,ref=ref,mae=y.values.mean(),base=r.values.mean(),delta=z.mean(),scene_lo=lo,scene_hi=hi,cross_lo=l,cross_hi=h,d17=z[:,0].mean(),d29=z[:,1].mean(),d43=z[:,2].mean()))
    pd.DataFrame(lines).to_csv(out/'time_pairs.csv',index=False)
    rows=[]
    for mode in ['front_lag3','front_avg','front_mix','front_linear']:
        src=main if mode=='front_linear' else root
        for seed in [17,29,43]:
            d=src/str(seed)/('v14_'+mode)
            r=dict(mode=mode,seed=seed)
            for key,metric in [('toy','response_path_velocity_mae'),('matched/shape_contrast','response_shape_velocity_mae')]:
                r[metric]=json.loads((d/key/'metrics.json').read_text())['groups']['all'][metric]['mean']
            rows.append(r)
    print(pd.DataFrame(rows).groupby('mode').mean())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('main',type=Path,help='original --extra run');p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    if not a.summarize:
        w=Writer(a.root/'toy',128)
        for tag,n,offset in [('train',192,310000),('val',48,410000),('test_id',64,510000)]:
            for i in range(n):w.add(tag,item(offset+i))
        w.close({'dataset':'synthetic-toy','dt':.1,'anchor':10})
        modes=['v14_front_lag3','v14_front_avg','v14_front_mix'];seeds=[17,29,43]
        with ProcessPoolExecutor(a.workers) as ex:
            rows=list(ex.map(fit,[(a.root,s,m) for m in modes for s in seeds]))
        with (a.out/'toy_time.csv').open('x',newline='') as out:
            w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        stage=a.root/'eval';stage.mkdir()
        (stage/'launch_config.json').write_text(json.dumps(dict(modes=modes,seeds=seeds)))
        for s in seeds:(stage/f'seed_{s}').symlink_to((a.root/str(s)).resolve(),target_is_directory=True)
        for l in [0,3]:run(stage,stage,a.out/f'time{l}',lag=l,stage=True)
    evaluate(a.main,a.root,a.out)
