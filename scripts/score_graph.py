"""Recall with independent centerline labels on a preselected cohort.
A gradeable positive has at least one acceptable path pair. A gradeable
negative has none. Unknown and incomplete rows are reported explicitly.
"""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np

def keyed(path):
    out={}
    with open(path) as f:
        for line in f:
            r=json.loads(line);key=(r['scenario_id'],r['track'])
            if key in out:raise ValueError('Duplicate row')
            out[key]=r
    return out

def score(candidates,truth,k=8):
    if k<1:raise ValueError(k)
    rows=defaultdict(list);unknown=0;unretrieved=0
    for i,r in truth.items():
        if r['acceptable'] is None:unknown+=1;continue
        accept={tuple(x) for x in r['acceptable']}
        if any(len(x)!=3 or x[0]>=x[1] or x[2]<0 for x in accept):raise ValueError('Expected [lane_low,lane_high,ordinal]')
        if i not in candidates:unretrieved+=1
        found=candidates.get(i,{}).get('ranked',[])
        for tag in set(['all',r.get('stratum','unspecified')]):
            rows[tag].append((i[0],bool(accept),bool(found),any(tuple(z['id']) in accept for z in found[:k]),
                              any(tuple(z['id']) in accept and z['in_crop'] for z in found)))
    result={}
    for tag,group in rows.items():
        pos=[r for r in group if r[1]];neg=[r for r in group if not r[1]]
        sc=defaultdict(list)
        for r in pos:sc[r[0]].append(float(r[3]))
        d=dict(positive_pairs=len(pos),positive_scenes=len(sc),negative_pairs=len(neg))
        if sc:
            means=np.array([np.mean(t) for t in sc.values()])
            rng=np.random.default_rng(17)
            boot=np.concatenate([rng.choice(means,(100,len(means))).mean(1) for _ in range(30)])
            d.update(scene_recall_at_k=float(means.mean()),scene_ci=np.quantile(boot,[.025,.975]).tolist(),
                     pair_recall_at_k=float(np.mean([r[3] for r in pos])),
                     pair_hit_also_in_crop_any_rank=float(np.mean([r[4] for r in pos])))
        if neg:d['negative_with_candidate_fraction']=float(np.mean([r[2] for r in neg]))
        result[tag]=d
    return dict(k=k,unknown=unknown,missing_candidate_rows=unretrieved,groups=result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--candidates',required=True);p.add_argument('--labels',required=True);p.add_argument('--k',type=int,default=8)
    a=p.parse_args();print(json.dumps(score(keyed(a.candidates),keyed(a.labels),a.k),indent=2))
