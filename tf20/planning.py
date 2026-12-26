"""Compare a fixed set of candidate policies against *external*, independently scored costs.
No simulator, logged-action substitution, candidate generation, or counterfactual labels here.
"""
from pathlib import Path
import numpy as np,pandas as pd,json,argparse
from .report import boot
def evaluate(pred,truth,baseline,out):
    keys=['scene','candidate'];rep=keys+['sim_seed']
    if pred.empty or truth.empty or pred.isna().any().any() or truth.isna().any().any():raise ValueError('Missing results')
    if pred.duplicated(keys+['model']).any() or truth.duplicated(rep).any():raise ValueError('Duplicates')
    if not np.isfinite(pred.pred_cost).all() or not np.isfinite(truth.eval_cost).all():raise ValueError('Nonfinite cost')
    if baseline not in set(pred.model):raise ValueError('No baseline')
    index=truth.groupby(keys).eval_cost.mean().sort_index()
    scores=pred.pivot(index=keys,columns='model',values='pred_cost').sort_index()
    if not index.index.equals(scores.index) or scores.isna().any().any():raise ValueError('Policy support mismatch')
    rows=[]
    for scene,block in truth.groupby('scene'):
        n=block.candidate.nunique()
        if n<2 or block.sim_seed.nunique()<2 or not (block.groupby('sim_seed').size()==n).all():raise ValueError('Require at least two common simulator seeds and two candidates per scene')
        cost=index.loc[scene]
        for name,v in scores.loc[scene].items():
            chosen=v.idxmin() # deterministic order after sorting
            a=v.rank();b=cost.rank()
            rows.append(dict(scene=scene,model=name,regret=float(cost[chosen]-cost.min()),
              cost=float(cost[chosen]),hit=float(cost[chosen]==cost.min()),tie=float((v==v.min()).sum()>1),
              rank=a.corr(b) if a.nunique()>1 and b.nunique()>1 else np.nan))
    data=pd.DataFrame(rows);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    table=[]
    for arm,w in data.groupby('model'):
        row=dict(model=arm,scenes=len(w))
        for m in ['regret','cost','hit','tie','rank']:
            t=data.pivot(index='scene',columns='model',values=m)
            v=(t[arm]-t[baseline]).dropna()
            row[m]=t[arm].mean();row[m+'_n']=len(v);row[m+'_delta']=v.mean()
            row[m+'_lo'],row[m+'_hi']=boot(v.to_numpy())
        table.append(row)
    pd.DataFrame(table).to_csv(out/'planning.csv',index=False)
    (out/'planning.json').write_text(json.dumps(dict(baseline=baseline,scope='External simulator costs required. Empirical best of finite candidate mean costs. Confidence intervals conditional on simulation means. Check Monte Carlo convergence separately.',scenes=len(data.scene.unique()))))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('pred','truth','baseline','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args()
    def load(f):return pd.read_csv(f,dtype={'scene':str,'candidate':str,'model':str,'sim_seed':str})
    evaluate(load(a.pred),load(a.truth),a.baseline,a.out)
