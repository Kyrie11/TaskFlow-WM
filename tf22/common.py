import os,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HOME=Path(os.getenv('TF_HOME','/data0/senzeyu2/TaskFlow-WM'))
R=HOME/'runs'
def code(last):
    h=hashlib.sha256()
    for d in ['taskflow']+['tf'+str(j) for j in range(20,last+1)]:
        for f in sorted((ROOT/d).glob('*.py')):h.update(f.read_bytes())
    return h.hexdigest()
def source(arm,seed):
    key=f'{arm}_{seed}'
    if seed==17:
        if arm in 'direct-off base-off base-nom base-rest refresh-off refresh-range refresh-maint dual-maint forced-maint'.split():
            return R/'round21/matched/jobs/main'/key,21
        if arm=='prior-maint':return R/'round20/matched/jobs/main'/key,20
    if seed in (29,43) and arm in 'direct-off base-off refresh-maint refresh-off prior-maint'.split():
        return R/'round21/replication/matched/jobs/rep'/key,20
    return None,None
def verify(d,v,c,arm,seed):
    prev=json.loads((d/'config.json').read_text())
    assert prev['seed']==seed and prev['ref']+'-'+prev['surface']==arm
    if prev['code_sha']!=code(v):raise ValueError(f'source changed {d}')
    for name in ['data_sha','index_hash','train_ids_sha','batch','horizon','jerk','hidden','epochs','warmup','lr','event_weight','budget','updates','panel','splits','samples','eval_batch','ce']:
        if c[name]!=prev[name]:raise ValueError((name,c[name],prev[name]))
    if not (d/'done.json').exists():raise FileNotFoundError(d)
