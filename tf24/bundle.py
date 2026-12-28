"""Create normal independently extractable ZIPs. Never split a single CSV across archives."""
from pathlib import Path
import hashlib,zipfile
from .config import *
from .report import REFS,summarize,refok
LIMIT=16*1024*1024

def done(a,s,d):
    try:
        z=read(d/'done.json')
        return not z['smoke'] and z['signature']==signature(a,s) and all((d/f'{t}.csv.gz').stat().st_size>0 for t in trials(a))
    except Exception:return False
def archives(folder,stem,items):
    parts=[];size=0;group=[]
    def write(files,k):
        p=folder/(stem+f'-{k:02d}.zip')
        with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for name,payload in files:z.writestr(name,payload)
        assert p.stat().st_size<LIMIT
        return dict(name=p.name,files=len(files),size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    for name,payload in items:
        cost=len(payload)+2*len(name)+256
        if cost>LIMIT-1024:raise ValueError('single file too large: '+name)
        if group and size+cost>LIMIT-65536:
            parts.append(write(group,len(parts)+1));group=[];size=0
        group.append((name,payload));size+=cost
    if group:parts.append(write(group,len(parts)+1))
    return parts

def pack():
    import traceback,time
    folder=OUT/('upload_'+str(time.time_ns()));folder.mkdir(parents=True)
    rep=folder/'report';rep.mkdir()
    dirs={};missing=[];refs=[];small=[]
    for k in REFS:
        for s in SEEDS:
            if not refok(k,s):refs.append([k,s])
    for arm in ARMS:
        for s in SEEDS:
            d=OUT/'jobs'/f'{arm}_{s}'
            if done(arm,s,d):
                dirs[arm,s]=d
                for p in d.iterdir():
                    if p.name in ('done.json','train.jsonl','grad.jsonl','scale.json'):small.append((str(p.relative_to(R)),p.read_bytes()))
            else:missing.append(d.name)
    info=dict(code=code(24),expected=3*len(ARMS),complete=len(dirs),missing=missing,missing_refs=refs,partial=bool(missing or refs))
    try:summarize(dirs,rep)
    except Exception:info.update(partial=True,report_error=traceback.format_exc())
    for p in [*OUT.glob('jobs/*/log.txt'),*OUT.glob('smoke/*/log.txt'),OUT/'start.log']:
        if p.exists() and '.old.' not in str(p):small.append((str(p.relative_to(R))+'.tail',p.read_bytes()[-6000:]))
    info['recovered_focal29']=False
    f=PREV/'focal_29'
    if (f/'focal.csv.gz').is_file() and (f/'done.json').is_file() and read(f/'done.json').get('code')==code(23):
        for k in ('done.json','focal.csv.gz'):small.append(('round23/jobs/focal_29/'+k,(f/k).read_bytes()))
        info['recovered_focal29']=True
    def details():
        # Lossless original per-scene evaluation records, including same-weight trials.
        for d in dirs.values():
            for p in sorted(d.glob('*.csv.gz')):yield str(p.relative_to(R)),p.read_bytes()
    info['details']=archives(folder,'R24-scenes',details())
    dump(rep/'bundle.json',info)
    for p in sorted(rep.iterdir()):
        payload=p.read_bytes();name='round24/report/'+p.name
        if len(payload)>500000:
            import gzip
            payload=gzip.compress(payload,compresslevel=5,mtime=0);name+='.gz'
        small.append((name,payload))
    info['reports']=archives(folder,'R24-report',small)
    dump(OUT/'latest.json',dict(info,folder=str(folder)))
    print('complete',len(dirs),'partial',info['partial'],'upload:',folder,flush=True)
    print('files:',[p['name'] for p in info['reports']+info['details']],flush=True)
    if 'report_error' in info:print(info['report_error'])
    return not info['partial']
