"""Measure actual train-step throughput. A throwaway model is reset per batch size."""
import sys,time,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from taskflow.common import setup,loader,move,manifest_hash
from taskflow.model import WorldModel,train_loss
import torch
import numpy as np

def run(a,bs):
    d=setup(a.seed,a.device)
    if d.type=='cuda':
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    model=WorldModel(a.mode,96).to(d).train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    ds=loader(a.data,'train',bs,a.workers,True,a.seed)
    if len(ds.dataset)<bs:raise ValueError('Need at least one full batch')
    it=iter(ds);dt=[];loads=[]
    def sync():
        if d.type=='cuda':torch.cuda.synchronize(d)
    for i in range(a.warmup+a.steps):
        sync();t=time.perf_counter()
        batch=next(it,None)
        if batch is None or len(batch['x'])!=bs:
            it=iter(ds);batch=next(it)
        q=time.perf_counter()
        b=move(batch,d)
        loss,_=train_loss(model,b,10,10,'measurement')
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
        sync()
        if i>=a.warmup:
            dt.append(time.perf_counter()-t);loads.append(q-t)
    return dict(batch=bs,n=a.steps,scenes_per_s=bs/np.mean(dt),p50_ms=1000*np.median(dt),p95_ms=1000*np.quantile(dt,.95),
                wait_pct=100*sum(loads)/sum(dt),steps_per_epoch=len(ds),allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if d.type=='cuda' else None,
                reserved_MiB=torch.cuda.max_memory_reserved()/2**20 if d.type=='cuda' else None)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',default='v14_local');p.add_argument('--workers',type=int,default=2);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--steps',type=int,default=40);p.add_argument('--warmup',type=int,default=8);p.add_argument('--device',default='cuda')
    p.add_argument('--batches',nargs='+',type=int,default=[8,16,32,64]);a=p.parse_args()
    if a.steps<1 or min(a.batches)<1 or a.warmup<0:p.error('invalid sweep')
    with open(a.out,'x') as out:
        for bs in a.batches:
            try:r=run(a,bs)
            except torch.cuda.OutOfMemoryError:r=dict(batch=bs,oom=True)
            r.update(config=vars(a),manifest=manifest_hash(a.data),torch=torch.__version__)
            print(json.dumps(r),file=out,flush=True);print(r,flush=True)
            if r.get('oom'):break
