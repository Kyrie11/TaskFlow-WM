"""WOMD-only v19 trainer and fixed-weight comparisons."""
import argparse,csv,hashlib,json,time,math
from pathlib import Path
import re,resource,os
import torch
from torch.utils.data import DataLoader
from taskflow.common import setup,move,dump,manifest_hash
from taskflow.model import rollout,train_loss
from taskflow.episodes15 import Joined,GROUPS,check_source,candidates
from taskflow.oracle15 import auxiliary
from .model import build,prepare,REF,SURF,EVENTS,event_loss,event_targets,temporal
from .extra import permuted
from .model import MARKED,marked,aligned
import numpy as np

class ShortJoined(Joined):
    """Only the first 31 state frames are needed after indexing. Same shuffle order."""
    def __getitem__(self,i):
        p,j=self.index[i]
        if p not in self.cache:
            if len(self.cache)>=self.capacity:self.cache.pop(next(iter(self.cache)))
            fields="x valid sid ids size lanes lane_ids lane_mask lane_s conflicts conflict_mask conflict_lane_ids".split()
            self.cache[p]={k:np.load(self.paths[p]/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in fields}
        d=self.cache.pop(p);self.cache[p]=d
        b={k:str(v[j]) if k=='sid' else np.array(v[j,:31] if k in ('x','valid') else v[j],copy=True) for k,v in d.items()}
        if b['sid']!=self.aux['sid'][i] or not np.array_equal(b['ids'],self.aux['ids'][i]):raise ValueError('Index order changed')
        b.update({'q_'+k:v[i] for k,v in self.aux.items() if k not in ('sid','ids')})
        return b

def data(a,sp,train=False):
    ds=ShortJoined(a.data,sp,a.index,a.latent if a.ref=='latent' else None)
    # One cache per worker, 12 mmap files per shard. Reserve descriptors for IPC.
    if 'TFWM_MMAP_SHARDS' not in os.environ:
        limit=resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        budget=(limit-256)//(12 if a.workers else 36) if limit>=0 else 512
        ds.capacity=max(1,min(512,len(ds.paths),budget))
    with np.load(Path(a.index)/(sp+'.npz'),allow_pickle=False) as z:
        ds.aux.update(series=z['series'])
        if not train or a.ref=='perm':ds.aux.update(perm=permuted(z))
    if a.ref=='freeid':
        with np.load(Path(a.prior)/(sp+'.npz'),allow_pickle=False) as z:
            if not np.array_equal(z['ids'],ds.aux['ids']) or not np.array_equal(z['sid'],ds.aux['sid']):raise ValueError('prior join')
            ds.aux['freeprior']=z['freeprior']
    sampler=None
    if train:
        keys=[hashlib.sha256(('subset19|'+str(x)).encode()).hexdigest() for x in ds.aux['sid']]
        a.budget=getattr(a,"budget",100)
        order=np.argsort(keys)[:max(1,len(keys)*a.budget//100)]
        a.train_scenes=len(order);a.train_ids_sha=hashlib.sha256(''.join(keys[i] for i in order).encode()).hexdigest()
        if a.budget<100:
            sampler=torch.utils.data.SubsetRandomSampler(order.tolist(),generator=torch.Generator().manual_seed(a.seed))
    return DataLoader(ds,batch_size=a.batch if train else a.eval_batch,
                      shuffle=train and sampler is None,sampler=sampler,generator=torch.Generator().manual_seed(a.seed),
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
    mr=torch.Generator(device=dev).manual_seed(1737)
    ur=torch.Generator(device=dev).manual_seed(1736)
    with path.open('x',newline='') as fp:
        wr=None
        for raw in dl:
            b,q,logits=prepare(net,move(raw,dev))
            y=b['x'][:,11:31];valid=b['valid'][:,10:31].all(1);valid[:,0]=False
            mask=valid[:,None].expand(-1,20,-1)
            # Explicit privileged replays only, never used in training or selection.
            if net.probe15.ref in ('clock','teacher'):
                ev,rsk,_=event_targets(q,b,19)
                b['forced17']=(ev&rsk)
                if net.probe15.ref=='teacher':
                    tgt=marked.targets(q,19)
                    seen=b['valid'][:,10:11].expand(-1,19,-1).gather(2,(tgt-1).clamp_min(0))
                    b['teacher17']=torch.where(seen,tgt,0)
            r=rollout(net,b,10,20)
            if net.probe15.ref in MARKED:
                marks17,log17=net.probe15.marks,net.probe15.traces
            noise=torch.randn((a.samples,len(y),20,y.size(2),2),generator=rng,device=dev)
            if net.probe15.surf.endswith('75'):noise=noise*.75
            from taskflow.fast_eval import duplicate
            B,N=valid.shape
            sampled=duplicate(b,a.samples)
            sampled['reset_uniform']=torch.rand((a.samples*B,N),generator=ur,device=dev)
            if net.probe15.ref in MARKED:sampled['mark_uniform']=torch.rand((a.samples*B,N),generator=mr,device=dev)
            s=rollout(net,sampled,10,20,noise=noise.flatten(0,1))['x'].unflatten(0,(a.samples,B))
            event_draws=net.probe15.traces
            vals=measures(r['x'],y,r['pre'],mask,s)
            vals.update(temporal(s,y,b['x'][:,10]))
            # Deterministic detection vs probability mass from noisy paths.
            det=(r['x'][...,3]-b['x'][:,10:11,:,3])
            vals['detected_meanpath']=((det[:,1:].abs()>=.5)&(det[:,:-1].abs()>=.5)&(det[:,1:]*det[:,:-1]>0)).any(1).float()
            vals['onset_gap']=vals['onset_pred']-vals['onset_rate']
            vals['onset_noise_gap']=vals['onset_pred']-vals['detected_meanpath']
            for j in (5,10,15,20):
                vals['v_bias'+str(j)]=(r['x'][:,:j,:,3]-y[:,:j,:,3]).mean(1)
            # Model sensitivity only, no generated ground truth. Change first feasible
            # ego endpoint, reuse remaining requested endpoints and deterministic decisions.
            if getattr(a,'splits','')=='val' and net.probe15.ref not in aligned.PRIV18+('clock','teacher') and net.probe15.ref not in ('oracle','flat','type','wrong','perm','coverage'):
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
            for tt in (5,10,15):
                vals['longitudinal_abs'+str(tt)]=lon[:,tt-1].abs()
                vals['lateral_abs'+str(tt)]=(-epos[:,tt-1,:,0]*h0.sin()+epos[:,tt-1,:,1]*h0.cos()).abs()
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
            event,risk,obs=event_targets(q,b,19)
            ok0,cost0=candidates(b['x'][:,10],b['valid'][:,10])
            g['front_competition']=g['front']&(ok0.sum(-1)>=2)
            g['front_disagree']=g['front_competition']&(cost0.masked_fill(~ok0,1e6).argmin(-1)!=0)
            g.update(aligned.slices(q,b,valid,event,risk,obs))
            # Event-relative paired errors, only populated for the supported label slices.
            hit19=event&risk
            idx19=hit19.long().argmax(1)+1
            dist19=(r['x'][...,:2]-y[...,:2]).norm(dim=-1)
            # Boundary k is first available when deciding prediction k+1.
            for key,rel in [('post1_5',range(5)),('post6_10',range(5,10))]:
                times=torch.arange(20,device=dev)[None,:,None]-idx19[:,None,:]
                choose=(times>=rel.start)&(times<rel.stop)
                g[key]=valid&hit19.any(1)&(idx19+rel.stop<=20)
                vals[key+'_ade']=(dist19*choose).sum(1)/len(rel)
            g['contest_early']=g['contest']&g['early_event']
            g['contest_mobile']=g['contest']&q['mobile17']
            # Natural transient versus persistent change in a continuously tracked old-ID cohort.
            series=q['series'][:,11:31]
            old=q['anchor']
            old_ok=b['valid'][:,10:31].gather(2,(old-1).clamp_min(0)[:,None].expand(-1,21,-1)).all(1)
            stable=(q['series'][:,8:11]==old[:,None]).all(1)&(old>0)&valid&old_ok
            g['flicker']=stable&(series>=0).all(1)&(series!=old[:,None]).any(1)&(series[:,-3:]==old[:,None]).all(1)&~hit19.any(1)
            g['old_missing']=valid&(old>0)&~old_ok
            if net.probe15.ref in EVENTS:
                # Tick 19 is the final attained boundary consumed by a 20-tick policy.
                if net.probe15.ref in MARKED:aligned.full_scores(marks17,log17,q,event,risk,vals)
                if net.probe15.ref in MARKED:marked.metrics(marks17,log17,q,event,risk,valid,g,vals)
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
            # Aggregate with grouped batched products. Disable TF32 for report sums.
            tasks=[k.startswith('task_') or k in ('anchor_hit','nearest_hit') for k in vals]
            metrics=torch.stack(list(vals.values()),-1)
            is_task=torch.tensor(tasks,device=dev)[None,None]
            old_tf=torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32=False
                averaged=torch.where(is_task,lab@metrics/nl[...,None].clamp_min(1),
                                       weights@metrics/count[...,None].clamp_min(1))
            finally:torch.backends.cuda.matmul.allow_tf32=old_tf
            table=torch.cat([count[...,None],nl[...,None],averaged],-1).cpu().numpy()
            if wr is None:
                wr=csv.writer(fp);wr.writerow(['key','group','actors','labeled',*vals])
            for sid,rows in zip(b['sid'],table):
                key=hashlib.sha256(sid.encode()).hexdigest()[:20]
                for group,row in zip(g,rows):
                    if row[0]>0:
                        row=row.copy()
                        for jj,nm in enumerate(vals):
                            if ((nm.startswith(('mark_','closest_')) or nm in ('joint_true19','time_mass19')) and group not in ('confirmed','mobile_confirmed','reachable','contest','early_event','late_event')) or (nm in ('joint19','soft_event19','time_joint19','time_ibs19','mass_error19') and group!='risk19'):row[2+jj]=float('nan')
                        for jj,nm in enumerate(vals):
                            if nm in ('post1_5_ade','post6_10_ade') and not nm.startswith(group+'_'):row[2+jj]=float('nan')
                        wr.writerow([key,group,int(row[0]),int(row[1]),*[float(v) if (row[1] or not k.startswith(('task_','anchor_hit','nearest_hit'))) and (not k.startswith('reset_') or group=='risk'+re.search(r'[0-9]+$',k).group()) else '' for k,v in zip(vals,row[2:])]])
        if wr is None:raise RuntimeError('No rows')

def gradient_check(net,q,b,motion,epoch,out):
    # Measure unweighted gradients on two final affine motion maps, before clipping.
    event,risk,_=event_targets(q,b,19)
    if not (event & risk).any().item():return False
    ce=marked.loss(net.probe15,q,event & risk)
    params=[net.head[-1].weight,net.probe15.res[-1].weight]
    def along(loss):
        grad=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        return torch.cat([torch.zeros_like(w)[:2] if g is None else g[:2] for g,w in zip(grad,params)],1)
    gm=along(motion);gc=along(ce)
    row=dict(epoch=epoch+1,events=int((event & risk).sum()),ce=ce.item(),motion=motion.item())
    for j,key in enumerate(('long','curvature')):
        v,w=gm[j],gc[j]
        row[key]=dict(motion=v.norm().item(),ce=w.norm().item(),
           cosine=(torch.nn.functional.cosine_similarity(v,w,dim=0).item() if min(v.norm().item(),w.norm().item())>1e-10 else None))
    with (out/'gradient.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    return True

def run(a):
    if a.ref in ('clock','teacher'):raise ValueError('privileged eval only')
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
    for folder in ('taskflow','tf19'):
        for f in sorted((Path(__file__).resolve().parents[1]/folder).glob('*.py')):sha.update(f.read_bytes())
    dump(out/'config.json',dict(vars(a),data_sha=manifest_hash(a.data),index_hash=meta['index_hash'],
         source=meta['source'],code_sha=sha.hexdigest(),updates=len(train)*a.epochs,params=sum(t.numel() for t in net.parameters())))
    best=math.inf
    for epoch in range(a.epochs):
        start=time.time();net.train()
        steps=1 if epoch<a.warmup else a.horizon
        wait_s=0.;stamp=time.perf_counter();checks=0
        for raw in train:
            wait_s+=time.perf_counter()-stamp
            b,q,logits=prepare(net,move(raw,dev))
            loss,_=train_loss(net,b,10,steps,'measurement')
            if a.ref in ('mark','cut','contextual','split') and steps==20 and epoch in (2,6,11) and checks<3:
                checks+=int(gradient_check(net,q,b,loss,epoch,out))
            if logits is not None and a.ref!='unsup':loss=loss+a.ce*auxiliary(logits,q['target'])
            loss=loss+a.event_weight*event_loss(net,q,b)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step()
            stamp=time.perf_counter()
        val0=time.perf_counter()
        net.eval();numer=denom=0
        with torch.no_grad():
            for raw in val:
                b,_,_=prepare(net,move(raw,dev))
                _,d=train_loss(net,b,10,a.horizon,'measurement')
                numer+=d['motion']*d['count'];denom+=d['count']
        scoreval=numer/denom
        if not math.isfinite(scoreval):raise FloatingPointError('bad val')
        row=dict(epoch=epoch+1,loader_wait_s=wait_s,shard_cache=train.dataset.capacity,val_s=time.perf_counter()-val0,val_motion=scoreval,seconds=time.time()-start,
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
        if a.surface in ('geo','link','fallback'):trials.append((a.ref,'gap'))
        elif a.surface!='off' and a.surface!='gap':trials.append((a.ref,'off'))
        if a.surface in ('link','fallback'):trials.append((a.ref,'geo'))
        if a.surface=='task':trials.extend([(a.ref,'linear'),(a.ref,'present'),(a.ref,'half')])
        if a.surface=='zone':trials.append((a.ref,'zreverse'))
        if a.ref=='base' and a.surface in ('off','long'):trials.append((a.ref,a.surface+'75'))
        if a.ref=='gold':trials.extend([(k,a.surface) for k in ('foil','pin','timed','early')])
        if a.ref=='memorygoal':trials.append(('staticgoal',a.surface))
        if a.ref in ('mark','cut','contextual','split'):trials.extend([(k,a.surface) for k in ('near','uniform','clock','teacher')])
        if a.surface=='idmem':trials.extend([(a.ref,'anymem'),(a.ref,'plainmem')])
        if a.surface=='linear':trials.append((a.ref,'instant'))
        if a.surface=='task':trials.append((a.ref,'tasklong'))
        if a.surface=='mem':trials.append((a.ref,'long'))
        if a.surface=='long':trials.extend([(a.ref,'delay'),(a.ref,'gain')])
        if a.ref=='post':trials.append(('pre',a.surface))
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
    durations={}
    for split in a.splits.split(','):
        dl=data(a,split)
        for ref,surf in trials:
            net.probe15.contextual18=a.ref in ('contextual','split','rule')
            net.probe15.ref=ref;net.probe15.surf=surf
            t0=time.perf_counter()
            score(net,dl,dev,a,out/f'{split}__{ref}-{surf}.csv')
            durations[f'{split}__{ref}-{surf}']=time.perf_counter()-t0
    dump(out/'done.json',dict(score_seconds=durations,score_peak_mb=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None,epoch=ck['epoch'],val=best,trials=trials))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','index','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--ref',choices=REF,required=True);p.add_argument('--surface',choices=SURF,default='off')
    p.add_argument('--budget',type=int,choices=[25,50,100],default=100)
    p.add_argument('--prior');p.add_argument('--event_weight',type=float,default=0.1)
    p.add_argument('--latent');p.add_argument('--replay',action='store_true')
    p.add_argument('--device',default='auto');p.add_argument('--splits',default='test_id,test_ood')
    for k,d in dict(horizon=10,seed=17,epochs=12,warmup=2,hidden=96,batch=32,eval_batch=8,workers=2,samples=4).items():
        p.add_argument('--'+k,type=int,default=d)
    for k,d in dict(ce=.05,lr=.0005,jerk=0.).items():p.add_argument('--'+k,type=float,default=d)
    a=p.parse_args()
    assert a.horizon in (10,20)
    assert a.samples>=2 and 0<=a.warmup<a.epochs and a.jerk>=0
    run(a)
