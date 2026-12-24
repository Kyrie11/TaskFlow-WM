import argparse,json,time
from pathlib import Path
import torch
from .common import setup,loader,move,manifest_hash,dump
from .model import WorldModel,train_loss
from .features import MODES

def run(a):
    device=setup(a.seed,a.device); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists():raise FileExistsError('Choose fresh --out (no auto-overwrite)')
    train=loader(a.data,'train',a.batch_size,a.workers,True,a.seed)
    val=loader(a.data,'val',a.batch_size,a.workers)
    model=WorldModel(a.mode,a.hidden).to(device);opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    digest=manifest_hash(a.data); dump(out/'config.json',dict(vars(a),device=str(device),manifest_sha256=digest))
    best=float('inf')
    rng=torch.Generator().manual_seed(a.seed+1)
    for epoch in range(a.epochs):
        now=time.time();model.train(); sums={};n=0
        steps=1 if epoch<a.warmup else a.horizon
        for j,b in enumerate(train):
            if a.max_batches and j>=a.max_batches:break
            b=move(b,device)
            # Fixed anchor during V0/V1: track selection uses anchor observations.
            start=int(torch.randint(10,min(60,90-steps)+1,(1,),generator=rng)) if a.random_anchor else 10
            # At later anchors, keep anchor-time selected tracks; ego must still be valid.
            loss,metrics=train_loss(model,b,start,steps,a.objective)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss epoch {epoch}, batch {j}')
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            for k,v in metrics.items():sums[k]=sums.get(k,0)+v
            n+=1
        model.eval(); vs=0.; vn=0
        with torch.no_grad():
            for j,b in enumerate(val):
                if a.max_val_batches and j>=a.max_val_batches:break
                _,m=train_loss(model,move(b,device),10,a.horizon,a.objective)
                vs+=m['motion']*m['count'];vn+=m['count']
        if n==0 or vn==0:raise RuntimeError('No train/validation batches')
        score=vs/vn
        row=dict(epoch=epoch+1,train={k:v/n for k,v in sums.items()},val_motion=score,steps=steps,
                 seconds=time.time()-now,validation_count=vn)
        row.update(train_batches=n,train_scenes_per_epoch=len(train.dataset) if not a.max_batches else None,
                   peak_allocated_mb=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                   peak_reserved_mb=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        ck=dict(mode=a.mode,hidden=a.hidden,state=model.state_dict(),epoch=epoch+1,seed=a.seed,manifest_sha256=digest,val_motion=score)
        torch.save(ck,out/'latest.pt')
        if score<best:best=score;torch.save(ck,out/'best.pt')
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',choices=MODES,default='relative');p.add_argument('--device',default='auto')
    p.add_argument('--seed',type=int,default=17);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--hidden',type=int,default=96);p.add_argument('--lr',type=float,default=.0005)
    p.add_argument('--horizon',type=int,default=10);p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--objective',choices=['auto','legacy','robust','measurement'],default='auto');p.add_argument('--random-anchor',action='store_true')
    p.add_argument('--max-batches',type=int,default=0);p.add_argument('--max-val-batches',type=int,default=0)
    a=p.parse_args(); assert a.hidden%4==0 and 1<=a.horizon<=80 and a.epochs>0
    run(a)
if __name__=='__main__':main()
