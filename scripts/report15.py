"""Scene-paired estimates. Optional bundle contains aggregate tables only."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def run(a):
    base=Path(a.base)
    configs=[];index={};runs={}
    incomplete=[]
    complete=[]
    for folder in sorted(f for f in base.glob('*') if f.is_dir()):
        d=folder/'done.json'
        try:
            done=json.loads(d.read_text())
            c=json.loads((folder/'config.json').read_text())
            files=[folder/f'{split}__{ref}-{surf}.csv' for split in c['splits'].split(',') for ref,surf in done['trials']]
            if not files or any(not f.is_file() or f.stat().st_size==0 for f in files):raise ValueError('missing tables')
        except (OSError,KeyError,ValueError,TypeError,AttributeError) as e:
            incomplete.append(folder.name)
            print('incomplete',folder.name,str(e))
            continue
        complete.append(d)
        tag=d.parent.name.rsplit('_',1)[0]
        if configs:
            for k in ('data_sha','index_hash','code_sha','epochs','batch','warmup','hidden','samples','eval_batch','lr','ce','splits','updates'):
                if c[k]!=configs[0][k]:raise ValueError('Incompatible '+k)
        configs.append(c)
        for pt in dict.fromkeys(files):
            split,target=pt.stem.split('__')
            name=tag if target==c['ref']+'-'+c['surface'] else tag+'@'+target
            if (split,name,c['seed']) in runs:raise ValueError(pt)
            runs[split,name,c['seed']]=pt
            index.setdefault((split,name),set()).add(c['seed'])
    if not configs or not runs:
        print("No complete runs with evaluation CSVs at",base.resolve())
        print("Expected BASE/<arm>_<seed>/done.json, config.json and <split>__<target>.csv")
        for d in sorted(base.glob('*')) if base.exists() else []:
            if d.is_dir():print(d.name,'done:',(d/'done.json').exists(),'log:',base/(d.name+'.log'))
        print("Existing summaries were left unchanged.")
        return 2
    if incomplete:print('Incomplete jobs. Only matched completed seeds will be used.')
    (base/'partial.json').write_text(json.dumps(incomplete))
    def read(pt):
        v=pd.read_csv(pt,dtype={'key':str}).set_index(['group','key']).sort_index()
        if not v.index.is_unique:raise ValueError(pt)
        return v
    summary=[]
    for (split,name,seed),pt in runs.items():
        v=read(pt);g=v.groupby(level=0)
        z=g.mean();z['actors']=g.actors.sum();z['labeled']=g.labeled.sum();z['scenes']=g.size()
        summary.append(z.reset_index().assign(split=split,arm=name,seed=seed))
    pd.concat(summary).to_csv(base/'summary.csv',index=False)
    pairs=['oracle-off base-off','oracle-off wrong-off','oracle-off coverage-off','oracle-off shuffle-off',
           'oracle-off type-off','oracle-off flat-off','pin-off refresh-off','online-off base-off',
           'online-off oracle-off','latent-off base-off','latent-off pin-off','latent-off online-off',
           'base-linear base-off','base-linear base-mask','base-linear base-shared','base-linear base-local',
           'base-quad base-linear','base-split base-linear','base-off-j005 base-off','base-off-j020 base-off',
           'base-linear-j005 base-linear','base-linear-j020 base-linear','wrong-task wrong-linear','oracle-task oracle-present','oracle-task wrong-task',
           'oracle-task oracle-linear wrong-task wrong-linear']
    for r in ['oracle','latent','online']:
        pairs.extend([f'{r}-task {r}-linear',f'{r}-linear {r}-off',f'{r}-task base-linear',
                      f'{r}-linear {r}-off base-linear base-off'])
    pairs.extend(sorted({k.split('@')[0]+' '+k for _,k in index if '@' in k}))
    rows=[];metrics=['ade','energy','speed','early','late','jerk','jerk8','lat','fde']
    for split in sorted({s for s,k in index}):
        for pair in pairs:
            names=pair.split()
            if any((split,n) not in index for n in names):continue
            seeds=sorted(set.intersection(*(index[split,n] for n in names)))
            if not seeds:continue
            tables=[]
            for seed in seeds:
                vs=[read(runs[split,n,seed]) for n in names]
                if any(not v[['actors','labeled']].equals(vs[0][['actors','labeled']]) for v in vs):raise ValueError(pair)
                t=vs[0][metrics]-vs[1][metrics]
                if len(names)==4:t=t-vs[2][metrics]+vs[3][metrics]
                tables.append(t)
            if any(not v.index.equals(tables[0].index) for v in tables):raise ValueError('Scene mismatch')
            for group,w in tables[0].groupby(level=0):
                A=np.stack([v.loc[group].values for v in tables])
                if not np.isfinite(A).all():raise ValueError('nonfinite '+pair)
                m=A.mean(0);n=len(m)
                rng=np.random.default_rng(1715)
                # Report scene CIs for preselected metrics and slices, keep other contrasts descriptive.
                ci={}
                if n>1 and group in ('all','assigned','compete','changed','front','group_replacement','group_reacquired','group_same_front','switch_compete','other_near'):
                    samples=np.concatenate([m[rng.integers(n,size=(50,n)),:3].mean(1) for _ in range(20)])
                    ci={k:v for k,v in zip(metrics,np.quantile(samples,[.025,.975],axis=0).T)}
                for i,k in enumerate(metrics):
                    lo,hi=ci.get(k,('',''))
                    rows.append(dict(split=split,contrast=pair,group=group,metric=k,n=n,seeds=' '.join(map(str,seeds)),
                                     delta=m[:,i].mean(),lo=lo,hi=hi,per_seed=' '.join('%.7g'%x for x in A[:,:,i].mean(1))))
    pd.DataFrame(rows).to_csv(base/'paired.csv',index=False)
    with zipfile.ZipFile(str(base)+'_summary.zip','w',zipfile.ZIP_DEFLATED) as z:
        for pt in [base/'summary.csv',base/'paired.csv',*[d.parent/k for d in complete for k in ('config.json','done.json','train.jsonl') if (d.parent/k).exists()]]:
            z.write(pt,str(pt.relative_to(base)))
        old_index=Path(configs[0]['index'])
        for pt in (base/'partial.json',base.parent/old_index.name/'cohort.json',Path(a.latent)/'discovery.json',Path(a.obs),Path(a.graph)/'graph.json',Path(a.graph)/'score.json'):
            if pt.is_file() and pt.stat().st_size:
                try:meta=json.loads(pt.read_text())
                except ValueError:continue
                if pt.name=='cohort.json' and meta.get('index_hash')!=configs[0]['index_hash']:continue
                if pt.name in ('discovery.json',Path(a.obs).name) and json.loads(pt.read_text())['index_hash']!=configs[0]['index_hash']:continue
                z.write(pt,pt.name)
    print(len(configs),'jobs',len(rows),'paired rows',str(base)+'_summary.zip')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',required=True);p.add_argument('--obs',default='/data0/senzeyu2/TaskFlow-WM/runs/obs15.json');p.add_argument('--latent',default='/data0/senzeyu2/TaskFlow-WM/runs/filter15');p.add_argument('--graph',default='/data0/senzeyu2/TaskFlow-WM/runs/graph15')
    raise SystemExit(run(p.parse_args()))
