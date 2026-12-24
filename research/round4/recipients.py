"""Post-hoc score decomposition ONLY. This is not an intervention on a WM."""
import numpy as np, pandas as pd
from pathlib import Path
import sys,json,io,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from taskflow.synthetic import item,paired
from taskflow.profile_v13 import exact_toy
from audit import seeds,stages,code
def run(root,out):
    truth={}; base=[]
    for i in range(64):
        d=item(200017+i);y,diff=exact_toy(d,1017+i)
        shape=np.diff(np.stack([q[1,:,1:5,3]-q[2,:,1:5,3] for q in y]),axis=0)[0]
        assert not shape[:,2:].any() and d['valid'][10].sum()==5
        key=f'toy-{200017+i}'
        truth[key+':matched']=abs(shape).mean(0)
        for sign in [-2,2]:
            q=paired(d,20,1017+i,sign)[0]
            v=abs(q[1,:,1:5,3]-q[2,:,1:5,3])
            assert not v[:,2:].any()
            weak=v.max(0)<.05; affected=v.max(0)>.1
            base.append(dict(sid=f'{key}:{sign:+d}',nweak=weak.sum(),wgt=v[:,weak].sum()/80,
                             zero=v.mean(),na=affected.sum(),azero=v[:,affected].mean() if affected.any() else np.nan))
    base=pd.DataFrame(base).set_index('sid')
    rows=[]; detail=[]
    for stage,ids in stages.items():
        with zipfile.ZipFile(root/f'v13_{stage}_results.zip') as z:
            for key in ids.split():
                if (stage,key) in [('mechanism','R'),('residual','N')]:continue
                for seed in seeds:
                    folder=f'seed_{seed}/{code[key]}/'
                    def df(tag):
                        return pd.read_csv(io.BytesIO(z.read(folder+tag+'/scenes.csv'))).set_index('sid')
                    t=df('reactive_toy').join(base)
                    assert t.nweak.notna().all()
                    np.testing.assert_allclose(t.response_path_zero_mae,t.zero,atol=2e-6)
                    # If we replace all low-response contrasts by 0, the removed error
                    # lies between |pred|-|truth| and |pred|+|truth| on those agents.
                    v=t.response_path_velocity_mae-t.nweak/4*t.response_path_false_abs
                    t['weak_zero_lower']=v;t['weak_zero_upper']=v+2*t.wgt
                    t['affected_contribution']=t.na/4*t.response_path_affected_mae.fillna(0)
                    t['others_contribution']=t.response_path_velocity_mae-t.affected_contribution
                    cols=['affected_contribution','others_contribution','weak_zero_lower','weak_zero_upper','azero']
                    for tag,sub in [('both',t),('brake',t.loc[t.index.str.endswith(':-2')]),('accel',t.loc[t.index.str.endswith(':+2')])]:
                        detail.append(dict(mode=key,seed=seed,group=tag,**sub[cols].groupby(sub.index.str.split(':').str[0]).mean().mean().to_dict()))
                    x=df('matched/shape_contrast')
                    a=np.stack([truth[k] for k in x.index])
                    np.testing.assert_allclose(x.truth_response_shape_velocity_abs,a.mean(1),atol=2e-6)
                    np.testing.assert_allclose(x.first_follower_zero_mae,a[:,0],atol=2e-6)
                    y=x.response_shape_velocity_mae-x.parallel_shape_false_abs/4
                    w=(x.first_follower_shape_mae+a[:,1])/4
                    for j,k in enumerate(x.index):
                        rows.append(dict(sid=k,key=key,seed=seed,original=x.response_shape_velocity_mae.iloc[j],zero=a[j].mean(),
                            zero_parallel=y.iloc[j],keep_first_only=w.iloc[j],first_gain=(a[j,0]-x.first_follower_shape_mae.iloc[j])/4,
                            parallel_cost=x.parallel_shape_false_abs.iloc[j]/4))
    f=pd.DataFrame(rows)
    u=f.groupby('key').mean(numeric_only=True).drop(columns='seed')
    rng=np.random.default_rng(17)
    for k,d in f.groupby('key'):
        v=(d.zero_parallel-d.zero).groupby(d.sid).mean().values
        u.loc[k,['delta_parallel_lo','delta_parallel_hi']]=np.quantile(rng.choice(v,(3000,len(v))).mean(1),[.025,.975])
    u.to_csv(out/'recipient_shape.csv')
    pd.DataFrame(detail).groupby(['mode','group']).mean().drop(columns='seed').to_csv(out/'recipient_path.csv')
    print(u.round(6).to_string());print(pd.DataFrame(detail).query("group=='both'").groupby('mode').mean(numeric_only=True).round(5))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
