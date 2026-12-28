"""Inventory checkpoint and dataset dependencies without loading model weights."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tf22.common import R,source,code
need={}
for seed in [17,29,43]:
    for arm in 'direct-off base-off base-nom base-rest refresh-off refresh-range refresh-maint dual-maint forced-maint'.split():
        d,v=source(arm,seed)
        if d:need[(d,v)]={'main'}
    for arm in ['base-off','refresh-maint','prior-maint']:
        d=(R/'round20/matched/jobs/main' if seed==17 else R/'round21/replication/matched/jobs/rep')/f'{arm}_{seed}'
        need.setdefault((d,20),set()).add('scale')
    if not (R/'round21/replication/focal20.csv').exists():
        for arm in ('prior-off','prior-maint','rule-off','rule-maint'):
            d=(R/'round20/matched/jobs/main' if seed==17 and arm!='rule-maint' else R/'round21/replication/matched/jobs/rep')/f'{arm}_{seed}'
            need.setdefault((d,20),set()).add('focal')
miss=[]
for (d,v),which in need.items():
    try:
        cfg=json.loads((d/'config.json').read_text())
        if cfg['code_sha']!=code(v):raise ValueError('source mismatch')
        e=json.loads((d/'done.json').read_text())['epoch']
        for f in ['best.pt']+(['last.pt'] if 'scale' in which and e!=12 else []):
            if not (d/f).is_file():raise FileNotFoundError(str(d/f))
    except Exception as exc:miss.append(dict(branches=sorted(which),path=str(d),error=str(exc)))
out=R/'round22';out.mkdir(exist_ok=True,parents=True)
t=dict(checked=len(need),problems=miss)
print(json.dumps(t,indent=2));(out/'parents22.json').write_text(json.dumps(t,indent=2))
