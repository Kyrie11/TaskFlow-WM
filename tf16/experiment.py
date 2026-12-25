"""WOMD-only v16 trainer and fixed-weight comparisons."""
import argparse,csv,hashlib,json,time,math
from pathlib import Path
import re
import torch
from torch.utils.data import DataLoader
from taskflow.common import setup,move,dump,manifest_hash
from taskflow.model import rollout,train_loss
from taskflow.episodes15 import Joined,GROUPS,check_source
from taskflow.oracle15 import auxiliary
from .model import build,prepare,REF,SURF,EVENTS,event_loss,event_targets,temporal
from .extra import permuted
import numpy as np

def data(a,sp,train=False):
    ds=Joined(a.data,sp,a.index,a.latent if a.ref=='latent' else None)
    with np.load(Path(a.index)/(sp+'.npz'),allow_pickle=False) as z:
        ds.aux.update(perm=permuted(z),series=z['series'])
    if a.ref=='freeid':
        with np.load(Path(a.prior)/(sp+'.npz'),allow_pickle=False) as z:
            if not np.array_equal(z['ids'],ds.aux['ids']) or not np.array_equal(z['sid'],ds.aux['sid']):raise ValueError('prior join')
            ds.aux['freeprior']=z['freeprior']
    return DataLoader(ds,batch_size=a.batch if train else a.eval_batch,
                      shuffle=train,generator=torch.Generator().manual_seed(a.seed),
                      num_workers=a.workers,pin_memory=torch.cuda.is_available(),
                      persistent_workers=sp in ('val','train') and a.workers>0)

def measures(pred,true,pre,mask,samples):
    err=pred[...,:2]-true[...,:2]
    lat=err[...,1]*true[...,2].cos()-err[...,0]*true[...,2].sin()
    d=(samples[...,:2]-true[None,...,:2]).norm(dim=-1).mean(0)
    S=len(samples)
    d=d-sum((samples[i,...,:2]-samples[j,...,:2]).norm(dim=-1)
            for i in range(S) for j in range(i))/(S*(S-1))
    speed=(pred[...,3]-true[...,3]).abs()
    jerk=(pred[...,4]-pre[...,4]).abs()*10
    valid_n=mask.sum(1).clamp_min(1)
    def mean(v):return (v*mask).sum(1)/valid_n
    return dict(ade=mean(err.norm(dim=-1)),energy=mean(d),lat=mean(lat.abs()),speed=mean(speed),
                early=speed[:,:5].mean(1),
                late=speed[:,-5:].mean(1),
                jerk=mean(jerk),jerk8=mean((jerk>8).float()),fde=err[:,-1].norm(dim=-1))

def groups(q,valid,x):
    y=q['target'];k=q['anchor'];dv=q['dv'][:,None]
    lead=k==1
    near=(x[:,0:1,:2]-x[...,:2]).norm(dim=-1)<25
    out=dict(all=valid,near=near,assigned=y>=0,unknown=y<0,positive=y>0,compete=q['compete'],
             changed=q['shuffle']!=y,future_ego=y==1,front=lead,brake=lead&(dv<-.5),
             accel=lead&(dv>.5),shared=q['ever_shared'],legacy=q['ever_old'],
             other_near=near&~lead,switch_compete=(q['group']==2)&q['compete'])
    for k2 in ('group','group5'):
        for i in [1,2,3,4,5,6,7]:out[k2+'_'+GROUPS[i]]=q[k2]==i
    out.update(perm_changed=y!=q['perm'],different=(y>=0)&(k>=0)&(y!=k),
               moving_change=(q['group']==2)&(x[...,3]>1),moving_front=lead&(x[...,3]>1),
               at_shared=q['role']%2==1,stable_lead=(q['group']==1)&lead,anchor_correct=(y>=0)&(k==y))
    return {k:v&valid for k,v in out.items()}

def relative_nearest(b):
    from taskflow.episodes15 import candidates
    ok,cost=candidates(b['x'][:,10],b['valid'][:,10])
    return torch.where(ok.any(-1),cost.masked_fill(~ok,1e6).argmin(-1)+1,0)

@torch.no_grad()
def score(net,dl,dev,a,path):
    rng=torch.Generator(device=dev).manual_seed(17)
    ur=torch.Generator(device=dev).manual_seed(1736)
    with path.open('x',newline='') as fp:
        wr=None
        for raw in dl:
            b,q,logits=prepare(net,move(raw,dev))
            y=b['x'][:,11:31];valid=b['valid'][:,10:31].all(1);valid[:,0]=False
            mask=valid[:,None].expand(-1,20,-1)
            r=rollout(net,b,10,20)
            noise=torch.randn((a.samples,len(y),20,y.size(2),2),generator=rng,device=dev)
            from taskflow.fast_eval import duplicate
            B,N=valid.shape
            sampled=duplicate(b,a.samples)
            sampled['reset_uniform']=torch.rand((a.samples*B,N),generator=ur,device=dev)
            s=rollout(net,sampled,10,20,noise=noise.flatten(0,1))['x'].unflatten(0,(a.samples,B))
            event_draws=net.probe15.traces
            vals=measures(r['x'],y,r['pre'],mask,s)
            vals.update(temporal(s,y,b['x'][:,10]))
            # Model sensitivity only, no generated ground truth. Change first feasible
            # ego endpoint, reuse remaining requested endpoints and deterministic decisions.
            if getattr(a,'splits','')=='val' and net.probe15.ref not in ('oracle','flat','type','wrong','perm','coverage'):
                from taskflow.physics import bounds,inverse_target
                _,applied,_,_=inverse_target(b['x'][:,10:30,0],b['x'][:,11:31,0])
                lo,hi=bounds(b['x'][:,10,0])
                plus=applied.clone();minus=applied.clone()
                plus[:,0,0]=torch.minimum(hi[:,0],applied[:,0,0]+.4)
                minus[:,0,0]=torch.maximum(lo[:,0],applied[:,0,0]-.4)
                pair=duplicate(b,2)
                path16=rollout(net,pair,10,20,ego_actions=torch.cat([plus,minus],0))
                # Sampled event curves were saved before this deterministic pressure check.
                up,dn=path16['x'].chunk(2)
                diff=up[...,3]-dn[...,3]
                vals['first_tick_abs']=diff[:,0].abs()
                vals['pressure_v10']=diff[:,9]
                vals['pressure_abs20']=diff[:,-1].abs()
                vals['pressure_ego20']=(up[:,-1,0,3]-dn[:,-1,0,3])[:,None].expand_as(diff[:,0])
            # Signed longitudinal displacement residual in a fixed pre-action frame.
            h0=b['x'][:,10,:,2]
            epos=r['x'][...,:2]-y[...,:2]
            lon=epos[...,0]*h0[:,None].cos()+epos[...,1]*h0[:,None].sin()
            vals['longitudinal_bias20']=lon[:,-1]
            vals['longitudinal_abs20']=lon[:,-1].abs()
            vals['lateral_abs20']=(-epos[:,-1,:,0]*h0.sin()+epos[:,-1,:,1]*h0.cos()).abs()
            vals['anchor_hit']=(q['anchor']==q['target']).float()
            vals['nearest_hit']=((relative_nearest(b)==q['target'])).float()
            if logits is not None:
                t=q['target'];pr=logits.softmax(-1)
                vals['task_ce']=-pr.gather(-1,t.clamp_min(0)[...,None]).squeeze(-1).clamp_min(1e-9).log()
                vals['task_hit']=(pr.argmax(-1)==t).float()
                vals['task_brier']=pr.square().sum(-1)+1-2*pr.gather(-1,t.clamp_min(0)[...,None]).squeeze(-1)
            g=groups(q,valid,b['x'][:,10])
            if net.probe15.ref in EVENTS:
                # Tick 19 is the final attained boundary consumed by a 20-tick policy.
                event,_,obs=event_targets(q,b,19)
                actual=event.float().cummax(1).values
                simulated=torch.stack(event_draws,1).unflatten(0,(a.samples,B)).mean(0)
                for t in (5,10,19):
                    at=actual[:,t-1];pr=simulated[:,t-1]
                    g[f'risk{t}']=valid&(obs[:,t-1]|at.bool())
                    vals[f'reset_brier{t}']=(at-pr).square()
                    vals[f'reset_constant_zero{t}']=at.square()
                    vals[f'reset_brier_corrected{t}']=(at-pr).square()-pr*(1-pr)/(a.samples-1)
                    vals[f'reset_freq{t}']=at
                    vals[f'reset_pred{t}']=pr
            # One row per scene and stratum. Keep a separate label denominator.
            weights=torch.stack(list(g.values()),1).float()
            count=weights.sum(-1)
            lab=weights*(q['target']>=0)[:,None];nl=lab.sum(-1)
            cells=[count,nl]
            for name,v in vals.items():
                task=name.startswith('task_') or name in ('anchor_hit','nearest_hit')
                cells.append(((lab if task else weights)*v[:,None]).sum(-1)/(nl if task else count).clamp_min(1))
            table=torch.stack(cells,-1).cpu().numpy()
            if wr is None:
                wr=csv.writer(fp);wr.writerow(['key','group','actors','labeled',*vals])
            for sid,rows in zip(b['sid'],table):
                key=hashlib.sha256(sid.encode()).hexdigest()[:20]
                for group,row in zip(g,rows):
                    if row[0]>0:
                        wr.writerow([key,group,int(row[0]),int(row[1]),*[float(v) if (row[1] or not k.startswith(('task_','anchor_hit','nearest_hit'))) and (not k.startswith('reset_') or group=='risk'+re.search(r'[0-9]+$',k).group()) else '' for k,v in zip(vals,row[2:])]])
        if wr is None:raise RuntimeError('No rows')

def run(a):
    check_source(a.data)
    if a.ref=='latent' and not a.latent:raise ValueError('need --latent')
    dev=setup(a.seed,a.device)
    meta=json.loads((Path(a.index)/'cohort.json').read_text())
    if meta['splits']['train']['assigned']['actors']==0 and a.ref not in ('base','pin','refresh','latent'):raise ValueError('No training references')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    train=data(a,'train',True);val=data(a,'val')
    net=build(a.ref,a.surface,a.hidden,a.jerk).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    sha=hashlib.sha256()
    for folder in ('taskflow','tf16'):
        for f in sorted((Path(__file__).resolve().parents[1]/folder).glob('*.py')):sha.update(f.read_bytes())
    dump(out/'config.json',dict(vars(a),data_sha=manifest_hash(a.data),index_hash=meta['index_hash'],
         source=meta['source'],code_sha=sha.hexdigest(),updates=len(train)*a.epochs,params=sum(t.numel() for t in net.parameters())))
    best=math.inf
    for epoch in range(a.epochs):
        start=time.time();net.train()
        steps=1 if epoch<a.warmup else 10
        for raw in train:
            b,q,logits=prepare(net,move(raw,dev))
            loss,_=train_loss(net,b,10,steps,'measurement')
            if logits is not None and a.ref!='unsup':loss=loss+a.ce*auxiliary(logits,q['target'])
            loss=loss+a.event_weight*event_loss(net,q,b)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step()
        net.eval();numer=denom=0
        with torch.no_grad():
            for raw in val:
                b,_,_=prepare(net,move(raw,dev))
                _,d=train_loss(net,b,10,10,'measurement')
                numer+=d['motion']*d['count'];denom+=d['count']
        scoreval=numer/denom
        if not math.isfinite(scoreval):raise FloatingPointError('bad val')
        row=dict(epoch=epoch+1,val_motion=scoreval,seconds=time.time()-start,
                 peak_mb=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None)
        with (out/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(row,flush=True)
        if scoreval<best:
            best=scoreval;torch.save(dict(state=net.state_dict(),epoch=epoch+1),out/'best.pt')
    ck=torch.load(out/'best.pt',map_location=dev,weights_only=True)
    net.load_state_dict(ck['state']);net.eval()
    trials=[(a.ref,a.surface)]
    if a.replay:
        if a.ref=='oracle':trials.extend([(k,a.surface) for k in ['wrong','perm','flat']])
        if a.ref=='pin':trials.append(('refresh',a.surface))
        if a.surface!='off':trials.append((a.ref,'off'))
        if a.surface=='task':trials.extend([(a.ref,'linear'),(a.ref,'present'),(a.ref,'half')])
        if a.surface=='zone':trials.append((a.ref,'zreverse'))
        if a.ref=='post':trials.append(('pre',a.surface))
    for split in a.splits.split(','):
        dl=data(a,split)
        for ref,surf in trials:
            net.probe15.ref=ref;net.probe15.surf=surf
            score(net,dl,dev,a,out/f'{split}__{ref}-{surf}.csv')
    dump(out/'done.json',dict(epoch=ck['epoch'],val=best,trials=trials))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','index','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--ref',choices=REF,required=True);p.add_argument('--surface',choices=SURF,default='off')
    p.add_argument('--prior');p.add_argument('--event_weight',type=float,default=0.1)
    p.add_argument('--latent');p.add_argument('--replay',action='store_true')
    p.add_argument('--device',default='auto');p.add_argument('--splits',default='test_id,test_ood')
    for k,d in dict(seed=17,epochs=12,warmup=2,hidden=96,batch=32,eval_batch=8,workers=2,samples=4).items():
        p.add_argument('--'+k,type=int,default=d)
    for k,d in dict(ce=.05,lr=.0005,jerk=0.).items():p.add_argument('--'+k,type=float,default=d)
    a=p.parse_args()
    assert a.samples>=2 and 0<=a.warmup<a.epochs and a.jerk>=0
    run(a)
