"""Isolated two-GPU queues. Run from the repository root; no shell interpolation."""
import argparse,concurrent.futures,fcntl,hashlib,itertools,json,os,queue,subprocess,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))
env=os.environ.get
HOME=Path(env('TF_HOME','/data0/senzeyu2/TaskFlow-WM')).resolve()
R=HOME/'runs';D=HOME/'data';OUT=R/'round22'
RAW=env('WOMD_ROOT','/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario')
MATCH='9d48f4ee89fac3010174e12a24be6c69548e304252df4c11c2331c6405b46c61'
IDX='bda0083a4c46ed625a6d7dc52a04780329bf23efc97a4c3b82df8563567614a9'
CODE='a55c7afb3f1de9ddc61f0c93c758e18fc17146490f2214cac0935cf55f8f7c9f'
FAMILIES={
 'core':'base-off direct-off base-nom base-rest base-copy base-core base-yaw base-noyaw refresh-off refresh-range refresh-maint',
 'event':'base-off refresh-maint forced-maint dual-maint dual-rescue',
 'pulse':'refresh-maint refresh-level refresh-pulse',
 'smoke':'base-off base-core base-copy dual-rescue',
}
def read(p):return json.loads(p.read_text())
def write(p,v):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def code(v15):
    h=hashlib.sha256()
    for dr in (['taskflow'] if v15 else ['taskflow','tf20','tf21','tf22']):
        for p in sorted((ROOT/dr).glob('*.py')):h.update(p.read_bytes())
    return h.hexdigest()
def run(*args,gpu=None):
    extra={} if gpu is None else {'CUDA_VISIBLE_DEVICES':gpu}
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True,env=dict(os.environ,**extra))
def paths(profile):
    if env("TF_REINDEX")=="1":
        suffix="" if profile=="matched" else "w"
        return D/("womd_v11_matched" if profile=="matched" else "womd15_wide"),R/("index16"+suffix),R/("filter16"+suffix),OUT/(profile+"_reindex")
    if profile=='matched':return D/'womd_v11_matched',R/'index15',R/'filter15',OUT/'matched'
    return D/'womd15_wide',R/'index15w',R/'filter15w',OUT/'wide'
def validate(data,idx,profile,strict=False):
    import numpy as np
    m=read(data/'manifest.json');h=sha(data/'manifest.json')
    meta=read(idx/'cohort.json')
    if h!=meta['data_sha']:raise ValueError(f'Wrong cohort: manifest {h} != index.data_sha {meta["data_sha"]}. Check doctor output, never edit the hashes.')
    if m.get('dataset')!='WOMD Scenario' or m['config']['map_policy']!='agent' or meta['source']!='post_window_proxy':raise ValueError('Expected real data, agent crop and proxy index')
    if m['config']['holdout_layout']!=('none' if profile=='wide' else 'junction'):raise ValueError('layout profile mismatch')
    if strict and (h!=MATCH or meta['index_hash']!=IDX or code(True)!=CODE):raise ValueError('Not exact V15 screen inputs/code. For a new replication use --replicate with a fresh --name.')
    digest=hashlib.sha256()
    for p in sorted(idx.glob('*.npz')):digest.update(bytes.fromhex(sha(p)))
    if digest.hexdigest()!=meta['index_hash']:raise ValueError('Index digest mismatch')
    for sp,parts in m['splits'].items():
        if not parts:continue
        with np.load(idx/(sp+'.npz'),allow_pickle=False) as z:
            sid=z['sid'];ids=z['ids']
        off=0
        for row in parts:
            root=data/row['path'];n=row['n']
            for key,arr in [('sid',sid),('ids',ids)]:
                if not np.array_equal(np.load(root/(key+'.npy'),allow_pickle=False),arr[off:off+n]):raise ValueError(f'Wrong {key} order in {root}')
            for k in ('x','valid','lane_s','conflict_lane_ids'):
                if not (root/(k+'.npy')).is_file():raise FileNotFoundError(root/k)
            off+=n
        if off!=len(sid):raise ValueError('Length mismatch')
    return meta
def doctor():
    info={'home':str(HOME),'code15':code(True),'expected_code':CODE,'expected_data':MATCH,'expected_index':IDX,'datasets':{},'indices':{},'filters':{},'legacy':{}}
    for p in D.glob('*/manifest.json'):info['datasets'][p.parent.name]=sha(p)
    for folder,glob,key in [('indices','index*/cohort.json','data_sha'),('filters','filter*/discovery.json','index_hash')]:
        for p in R.glob(glob):
            try:d=read(p);info[folder][p.parent.name]={k:d.get(k) for k in ['data_sha','index_hash','source']}
            except Exception as e:info[folder][p.parent.name]=str(e)
    for name in ('v15_confirm','v15_screen','ab15','cd15','ef15','v15_b64','wide15','wide15confirm'):
        d=R/name
        if d.is_dir():info['legacy'][name]={'done':len(list(d.glob('*/done.json'))),'incomplete':[p.name for p in d.iterdir() if p.is_dir() and not (p/'done.json').exists()],'wrong_cohort':sum('Wrong cohort' in p.read_text(errors='replace')[-4096:] for p in d.glob('*.log'))}
    for profile in ('matched','wide'):
        try:validate(*paths(profile)[:2],profile,profile=='matched');info[profile]='validated'
        except Exception as e:info[profile]=str(e)
    write(OUT/'doctor.json',info);print(json.dumps(info,indent=2))
def plan(a):
    v15=False
    if v15 and (len(a.stages)>1 or a.profile!='matched'):raise ValueError('confirm15 is a separate matched queue')
    if ('types' in a.stages)!=(a.profile=='wide') or ('types' in a.stages and (len(a.stages)!=1 or a.budget!=100)):
        raise ValueError('Use types alone with --profile wide --budget 100. Other stages use matched.')
    if 'smoke' in a.stages and len(a.stages)>1:raise ValueError('smoke must be separate')
    name=a.name or '_'.join(a.stages)
    if not name.replace('_','').replace('-','').isalnum():raise ValueError(name)
    data,idx,lat,o=paths(a.profile);base=o/'jobs'/name
    splits=a.splits or ('test_id,test_ood' if v15 else 'val')
    if not set(splits.split(','))<=({'test_id','val'} if a.profile=='wide' else {'test_id','test_ood','val'}) or len(set(splits.split(',')))!=len(splits.split(',')):raise ValueError(splits)
    seeds=sorted(set(a.seeds or ([17,29,43] if v15 else [17])))
    modes=list(dict.fromkeys(k for t in a.stages for k in FAMILIES[t].split()))
    cfg={}
    for mode,seed in itertools.product(modes,seeds):
        ref,surface=mode.split('-')
        key=f'{mode}_{seed}'
        opt=dict(panel='wide' if a.profile=='wide' else 'full',data=str(data),index=str(idx),out=str(base/key),ref=ref,surface=surface,seed=seed,
                 splits=splits,device='cuda',epochs=3 if 'smoke' in a.stages else 12,warmup=2,jerk=0. if v15 else .02,
                 budget=a.budget,horizon=a.horizon,workers=a.workers,batch=32,eval_batch=a.eval_batch,samples=4 if v15 else a.samples)
        if ref=='latent':opt['latent']=str(lat)
        if ref=='freeid':opt['prior']=str(o/'diagnostics')
        cfg[key]=opt
    return base,v15,cfg
def train(a):
    from tf22.report import report
    base,v15,cfg=plan(a)
    print(base,len(cfg),'jobs',a.gpus,a.jobs,'jobs per GPU',flush=True)
    if 'pulse' in a.stages and (a.budget!=100 or a.splits!='val' or not set(a.seeds)<={17,29,43}):
        raise ValueError('adapter requires canonical training parents')
    if a.command=='plan':
        for k,v in cfg.items():print(k,v['splits'])
        return
    data,idx,lat,o=paths(a.profile)
    meta=validate(data,idx,a.profile,True)
    if not set(next(iter(cfg.values()))['splits'].split(','))<=meta['splits'].keys():raise ValueError('Missing split')
    hashes={}
    if 'discovery' in a.stages:
        for p in (lat/'discovery.json',o/'diagnostics/diagnostics.json'):
            if read(p)['index_hash']!=meta['index_hash'] or read(p)['data_sha']!=meta['data_sha']:raise ValueError(p)
            hashes[p.name]=sha(p)
        if read(o/'diagnostics/diagnostics.json')['latent_sha']!=sha(lat/'discovery.json'):raise ValueError('filter changed')
    base.mkdir(exist_ok=True,parents=True)
    lock=(base/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=dict(v15=v15,hashes=hashes,data_sha=meta['data_sha'],index_hash=meta['index_hash'],code_sha=code(v15),jobs=cfg,replicate=a.replicate)
    if (base/'plan.json').exists() and read(base/'plan.json')!=spec:raise ValueError('Plan changed. Use a new --name.')
    write(base/'plan.json',spec)
    q=queue.Queue()
    for k,v in cfg.items():
        root=base/k
        if (root/'done.json').exists():
            c=read(root/'config.json')
            if any(c.get(t)!=u for t,u in v.items()) or any(c[t]!=spec[t] for t in ('code_sha','data_sha','index_hash')):raise ValueError(k)
            continue
        if root.exists():
            archived=o/'incomplete'/base.name/(k+'_'+str(time.time_ns()))
            archived.parent.mkdir(exist_ok=True,parents=True);root.rename(archived)
        cmd=[sys.executable,'-u','-m','taskflow.experiment15' if v15 else 'tf22.experiment','--replay']
        for t,u in v.items():cmd+=['--'+t,str(u)]
        q.put((k,cmd))
    if not q.empty():
        for gpu in a.gpus:run('-c','import torch; assert torch.cuda.is_available(), "CUDA missing"',gpu=gpu)
        if not v15:run('scripts/check22.py','--data',data,'--index',idx,'--latent',lat,'--prior',o/'diagnostics','--modes',*sorted(set(k.rsplit('_',1)[0] for k in cfg)),gpu=a.gpus[0])
    def loop(gpu):
        while True:
            try:k,cmd=q.get_nowait()
            except queue.Empty:return
            print('start',gpu,k,flush=True)
            start17=time.time()
            with (base/(k+'.log')).open('a') as f:
                print(json.dumps(dict(gpu=gpu,started=time.time())),file=f,flush=True)
                rc=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT).returncode
            write(base/(k+'.timing.json'),dict(gpu=gpu,elapsed=time.time()-start17,rc=rc))
            print('exit',gpu,k,rc,flush=True)
    with concurrent.futures.ThreadPoolExecutor(len(a.gpus)*a.jobs) as pool:list(pool.map(loop,a.gpus*a.jobs))
    report(base,cfg)
    if read(base/'status.json')['partial']:raise SystemExit('Partial results saved. Check *.log, retry same command after fixing cause.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['plan','run','doctor','report'])
    p.add_argument('stages',nargs='*')
    p.add_argument('--name',default='main')
    p.add_argument('--seeds',nargs='+',type=int,default=[17])
    p.add_argument('--gpus',nargs='+',default=['0','1'])
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--budget',type=int,choices=[25,100],default=100)
    p.add_argument('--splits',default='val')
    p.set_defaults(profile='matched',workers=1,samples=8,eval_batch=16,horizon=20,replicate=False)
    a=p.parse_args()
    if a.command=='doctor':return doctor()
    if a.command=='report':
        from tf22.report import report
        for d in OUT.glob('matched/jobs/*/plan.json'):
            with (d.parent/'.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                report(d.parent,read(d)['jobs'])
        return
    if a.jobs<1 or len(set(a.gpus))!=len(a.gpus) or not a.stages or not set(a.stages)<=FAMILIES.keys():p.error('invalid queue')
    train(a)
if __name__=='__main__':main()
