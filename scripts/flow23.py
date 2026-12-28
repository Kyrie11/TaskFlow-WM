"""One scheduler, independent tasks, atomic success markers, no deletion of old runs."""
import os,sys,fcntl,json,time,subprocess,threading,queue,zipfile,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from flow22 import validate
from tf23.config import *
def doctor():
    a=validate(HOME/'data/womd_v11_matched',R/'index15','matched')
    import torch
    assert torch.cuda.is_available()
    errors=[]
    for arm in sorted({parent(k) for k in ARMS}):
        for seed in SEEDS:
            d=OLD/f'{arm}_{seed}'
            try:
                c=read(d/'config.json')
                assert (d/'done.json').exists() and (d/'best.pt').stat().st_size>0
                assert c['code_sha']==code(22) and c['index_hash']==a['index_hash'] and c['data_sha']==a['data_sha']
                assert c['train_scenes']==3952 and c['samples']==8 and c['eval_batch']==16 and c['seed']==seed
            except Exception as err:errors.append([str(d),repr(err)])
    print('common input OK; missing or mismatched parents',errors,flush=True)
    return errors

def done(arm,seed,path):
    try:
        z=read(path/'done.json')
        files=['focal'] if arm=='focal' else TESTS.get(arm,'normal').split()
        return not z['smoke'] and z['signature']==fingerprint(arm,seed) and all((path/(k+'.csv.gz')).stat().st_size>0 for k in files)
    except Exception:return False

def work(smoke):
    ids=os.getenv('GPUS','0,1').split(',');jobs=int(os.getenv('JOBS','3'))
    assert 1<=jobs and len(ids)==len(set(ids))
    root=OUT/('smoke' if smoke else 'jobs');root.mkdir(exist_ok=True)
    q=queue.Queue()
    for arm in ARMS:
        for seed in ((17,) if smoke else SEEDS):
            d=root/f'{arm}_{seed}'
            if not smoke and done(arm,seed,d):continue
            q.put((arm,seed,d))
    failed=[]
    def worker(gpu):
        while True:
            try:arm,seed,d=q.get_nowait()
            except queue.Empty:return
            try:
                if d.exists():d.rename(d.with_name(d.name+'.old.'+str(time.time_ns())))
                d.mkdir()
                print('start',gpu,d.name,flush=True)
                with (d/'log.txt').open('w') as f:
                    subprocess.run([sys.executable,'-u','-m','tf23.train',arm,str(seed),str(d),str(int(smoke))],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
                assert (d/'done.json').exists() and (smoke or done(arm,seed,d))
                print('ok',d.name,flush=True)
            except Exception:
                traceback.print_exc();failed.append(d.name)
    ts=[threading.Thread(target=worker,args=(g,)) for _ in range(jobs) for g in ids]
    for t in ts:t.start()
    for t in ts:t.join()
    print('failed',failed,flush=True)
    return not failed

def pack():
    from tf23.report import summarize
    dirs={};missing=[];entries=[]
    for arm in ARMS:
        for seed in SEEDS:
            d=OUT/'jobs'/f'{arm}_{seed}'
            if done(arm,seed,d):
                dirs[arm,seed]=d
                for p in d.iterdir():
                    if p.name in ('done.json','train.jsonl','grad.jsonl') or p.name.endswith('.csv.gz'):entries.append(p)
            else:missing.append(d.name)
    report=OUT/('report_'+str(time.time_ns()));report.mkdir()
    status=dict(expected=len(ARMS)*3,complete=len(dirs),missing=missing,code=code(23),partial=bool(missing))
    try:summarize(report,dirs)
    except Exception:
        status.update(partial=True,report_error=traceback.format_exc())
    dump(report/'bundle.json',status)
    dump(OUT/'latest.json',{**status,'folder':report.name})
    dest=R/'TaskFlow-WM-R23-upload.zip'
    with zipfile.ZipFile(dest.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in entries:z.write(p,str(p.relative_to(R)))
        for p in report.iterdir():z.write(p,'round23/report/'+p.name)
        for p in [*OUT.glob('jobs/*/log.txt'),*OUT.glob('smoke/*/log.txt'),OUT/'start.log']:
            if p.exists() and '.old.' not in str(p):z.writestr(str(p.relative_to(R))+'.tail',p.read_bytes()[-8000:])
    dest.with_suffix('.tmp').replace(dest)
    print(status,dest,flush=True)
    return not status['partial']

def main(cmd):
    if cmd=='plan':
        print('arms',len(ARMS),'jobs',len(ARMS)*len(SEEDS),'parents',sorted(set(map(parent,ARMS))));return True
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('w') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if cmd=='pack':return pack()
        if cmd=='doctor':return not doctor()
        if cmd not in ('all','smoke','resume'):raise ValueError(cmd)
        try:
            errors=doctor()
            if cmd!='resume':
                ok=work(True)
                if cmd=='smoke' or not ok:return ok and not errors
            return work(False) and not errors
        finally:
            if cmd!='smoke' and not pack():sys.exit(2)
if __name__=='__main__':sys.exit(0 if main(sys.argv[1]) else 1)
