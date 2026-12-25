"""Shared GPU launcher. One queue per invocation, no device lock, no shell."""
import argparse,os,sys,itertools,subprocess,json,queue,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STAGES={
 'oracle':'base-off oracle-off wrong-off type-off flat-off coverage-off shuffle-off',
 'identity':'refresh-off pin-off',
 'online':'online-off online-linear online-task',
 'surface':'base-off base-mask base-local base-shared base-linear base-quad base-split',
 'factor':'base-off base-linear oracle-off oracle-linear oracle-task oracle-present wrong-linear wrong-task',
 'latent':'latent-off latent-linear latent-task',
 'smooth':'base-off base-linear base-off-j005 base-off-j020 base-linear-j005 base-linear-j020'}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stages',nargs='+',choices=list(STAGES))
    p.add_argument('--plan',action='store_true');p.add_argument('--replay',action='store_true')
    p.add_argument('--splits',default='test_id,test_ood')
    a=p.parse_args()
    g=os.environ.get
    store=Path(g('TF_HOME','/data0/senzeyu2/TaskFlow-WM'))
    data=g('DATA',str(store/'data/womd_v11_matched'));index=g('INDEX',str(store/'runs/index15'))
    latent=g('LATENT',str(store/'runs/filter15'));base=Path(g('BASE',str(store/'runs/v15')))
    gpu=g('GPUS','0 1').split();workers=int(g('JOBS_PER_GPU',2))
    seeds=[int(v) for v in g('SEEDS','17').split()]
    assert gpu and workers>=1 and seeds and all(v in ('val','test_id','test_ood') for v in a.splits.split(','))
    modes=list(dict.fromkeys(k for t in a.stages for k in STAGES[t].split()))
    q=queue.Queue();failed=[]
    if not a.plan:
        if not (Path(index)/'cohort.json').exists():raise FileNotFoundError(index)
        if 'latent' in a.stages and not (Path(latent)/'discovery.json').exists():raise FileNotFoundError(latent)
        import hashlib
        if hashlib.sha256((Path(data)/'manifest.json').read_bytes()).hexdigest()!=json.loads((Path(index)/'cohort.json').read_text())['data_sha']:
            raise ValueError(f'Wrong cohort: {data} vs {index}. Run scripts/flow16.py doctor first')
        base.mkdir(exist_ok=True,parents=True)
    for mode,seed in itertools.product(modes,dict.fromkeys(seeds)):
        ref,surf,*reg=mode.split('-')
        out=base/(mode+'_'+str(seed));jerk=int(reg[0][1:])/1000 if reg else 0.
        cfg=dict(data=data,index=index,out=str(out),ref=ref,surface=surf,seed=seed,jerk=jerk,
                 batch=int(g('BATCH',32)),eval_batch=int(g('EVAL_BATCH',8)),workers=int(g('WORKERS',2)),
                 epochs=int(g('EPOCHS',12)),warmup=int(g('WARMUP',2)),splits=a.splits,device='cuda')
        if ref=='latent':cfg['latent']=latent
        args=[sys.executable,'-u','-m','taskflow.experiment15']
        for k,v in cfg.items():args.extend(['--'+k,str(v)])
        if a.replay:args.append('--replay')
        if a.plan:print(' '.join(args));continue
        if out.exists():
            if not (out/'done.json').exists():raise FileExistsError(f'Unfinished {out}, move it before retry')
            old=json.loads((out/'config.json').read_text())
            if any(old[k]!=v for k,v in cfg.items()) or old['replay']!=a.replay:raise ValueError(f'Config differs {out}')
            import hashlib
            sha=hashlib.sha256()
            for f in sorted((ROOT/'taskflow').glob('*.py')):sha.update(f.read_bytes())
            if old['index_hash']!=json.loads((Path(index)/'cohort.json').read_text())['index_hash'] or old['code_sha']!=sha.hexdigest():raise ValueError(f'Stale {out}')
            print('skip',out);continue
        q.put((out,args))
    def launch(gpu_id):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu_id,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 PYTHONPATH=str(ROOT)+os.pathsep+g('PYTHONPATH',''))
        while True:
            try:out,args=q.get_nowait()
            except queue.Empty:return
            print('start',gpu_id,out,flush=True)
            with (base/(out.name+'.log')).open('a') as log:
                rc=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            print('done',gpu_id,out,rc,flush=True)
            if rc:failed.append(out.name)
    if a.plan:return
    print(q.qsize(),'jobs, shared GPUs',gpu,workers,'per GPU',flush=True)
    with concurrent.futures.ThreadPoolExecutor(len(gpu)*workers) as pool:
        list(pool.map(launch,gpu*workers))
    if failed:raise RuntimeError(failed)
if __name__=='__main__':main()
