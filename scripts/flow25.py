"""One scheduler, independent tasks, atomic success markers, no deletion of old runs."""
import os,sys,fcntl,json,time,subprocess,threading,queue,zipfile,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from flow22 import validate
from tf25.config import *
from tf25.bundle import done,pack
from tf25.report import refok
from tf25 import report as report25
from recover25 import focal
report25.focus=focal  # preserve code(25) and all training signatures
def doctor():
    a=validate(HOME/'data/womd_v11_matched',R/'index15','matched')
    import torch
    assert torch.cuda.is_available()
    errors=[]
    for seed in SEEDS:
        for arm in ['strong','goalRead','eventRead','openQuarter']:
            d=parent(seed,arm);c=read(d/'config.json')
            assert (d/'done.json').exists()
            assert c['code_sha']==code(22) and c['index_hash']==a['index_hash'] and c['data_sha']==a['data_sha']
            assert c['train_scenes']==3952 and c['samples']==8 and c['eval_batch']==16 and c['seed']==seed
            if arm not in GRAD:
                src=source(seed,arm);z=read(src/'done.json')
                cp=checkpoint(seed,arm)
                if not cp.is_file():raise FileNotFoundError(cp)
                if cp.name=='best.pt':assert z['arm']=='jointAdapter' and len(z['extra'])==2
                print('weight',arm,seed,cp,flush=True)
                assert z['code']==code(24 if arm in REPLAY else 23) and z['train_sha']==c['train_ids_sha']
                assert z['seed']==seed and not z['smoke']
        for k in REFS:
            if not refok(k,seed):errors.append([k,seed])
    print('inputs OK. missing V23/V24 comparisons:',errors,flush=True)
    return errors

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
                    subprocess.run([sys.executable,'-u','-m','tf25.train',arm,str(seed),str(d),str(int(smoke))],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
                assert (d/'done.json').exists() and (smoke or done(arm,seed,d))
                print('ok',d.name,flush=True)
            except Exception:
                traceback.print_exc();failed.append(d.name)
    ts=[threading.Thread(target=worker,args=(g,)) for _ in range(jobs) for g in ids]
    for t in ts:t.start()
    for t in ts:t.join()
    print('failed',failed,flush=True)
    return not failed

def main(cmd):
    if cmd=='plan':
        print('arms',len(ARMS),'jobs',len(ARMS)*len(SEEDS),'parents',[str(parent(s,a)) for s in SEEDS for a in ("strong","goalRead")]);return True
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('w') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if cmd=='pack':return pack()
        if cmd=='doctor':return not doctor()
        if cmd not in ('all','smoke','resume'):raise ValueError(cmd)
        errors=doctor()
        try:
            if cmd!='resume':
                ok=work(True)
                if cmd=='smoke' or not ok:return ok and not errors
            return work(False) and not errors
        finally:
            if cmd!='smoke' and not pack() and sys.exc_info()[0] is None:sys.exit(2)
if __name__=='__main__':sys.exit(0 if main(sys.argv[1]) else 1)
