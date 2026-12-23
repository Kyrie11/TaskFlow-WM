"""Paired scene-level differences; same exact scene IDs required."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from .common import dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True);p.add_argument('--out',required=True)
    p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--seed',type=int,default=17)
    a=p.parse_args()
    def read(p):
        with open(p,newline='') as f:return {v['sid']:v for v in csv.DictReader(f)}
    mp=[Path(q).with_name('metrics.json') for q in (a.baseline,a.candidate)]
    if all(q.is_file() for q in mp):
        one,two=[json.loads(q.read_text()) for q in mp]
        for k in ('manifest_sha256','split'):
            if one.get(k)!=two.get(k):raise ValueError(f'Comparison metadata mismatch: {k}')
        for k in ('horizon','samples','seed','batch_size','logged_ego','max_scenes','profile_suite','matched'):
            if one.get('config',{}).get(k)!=two.get('config',{}).get(k):raise ValueError(f'Comparison config mismatch: {k}')
    x=read(a.baseline);y=read(a.candidate)
    if set(x)!=set(y):raise ValueError('Paired comparisons require identical scene IDs')
    rng=np.random.default_rng(a.seed);out={}
    for k in next(iter(x.values())):
        if k in ('sid','layout','near_ego') or k not in next(iter(y.values())):continue
        vals={}
        for sid in sorted(x):
            if x[sid][k] and y[sid][k]:
                cluster=sid.split(':')[0] # two toy alternatives belong to the same episode
                vals.setdefault(cluster,[]).append(float(y[sid][k])-float(x[sid][k]))
        delta=np.array([np.mean(v) for v in vals.values()])
        if len(delta):
            boot=[rng.choice(delta,len(delta),replace=True).mean() for _ in range(a.bootstrap)]
            out[k]={'candidate_minus_baseline':float(delta.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'n_clusters':len(delta)}
    dump(a.out,out)
if __name__=='__main__':main()
