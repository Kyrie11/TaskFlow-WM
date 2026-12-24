from pathlib import Path
from collections import Counter
import sys,json,zipfile
root=Path(sys.argv[1])
jobs=[];out={}
for stage in ['control','free_binding','mechanism','residual']:
    with zipfile.ZipFile(root/f'v13_{stage}_results.zip') as z:
        tasks=json.loads(z.read('parallel_status.json'))['jobs']
    jobs.extend(tasks)
    out[stage]=[min(j['start_s'] for j in tasks),max(j['start_s']+j['elapsed_s'] for j in tasks)]
for g in sorted({j['gpu'] for j in jobs}):
    events=sorted([(j['start_s']+k*j['elapsed_s'],1-2*k) for j in jobs if j['gpu']==g for k in [0,1]])
    n=0;last=events[0][0];times=Counter()
    for t,d in events:
        times[n]+=t-last;n+=d;last=t
    out['GPU'+g+'_pipeline_count_seconds']=times
print(json.dumps(out,indent=2))
