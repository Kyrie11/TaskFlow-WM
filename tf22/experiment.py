"""WOMD-only v22 trainer and fixed-weight comparisons."""
import argparse,csv,hashlib,json,time,math
from pathlib import Path
import re,resource,os
import torch
from torch.utils.data import DataLoader
from taskflow.common import setup,move,dump,manifest_hash
from taskflow.model import rollout,train_loss
from taskflow.episodes15 import Joined,GROUPS,check_source,candidates
from taskflow.oracle15 import auxiliary
from .model import build,prepare,EVENTS,event_loss,event_targets
from tf20.extra import permuted
from .model import MARKED,marked
from tf20 import aligned
import numpy as np

from tf21.experiment import data, measures, groups, relative_nearest
from tf20.model import event_targets as event20
from tf22.common import code,source,verify
from tf21.model import temporal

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
            net.probe15.use20=[]
            net.probe15.monitor20=True
            r=rollout(net,b,10,20)
            net.probe15.monitor20=False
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
            if net.probe15.use20:
                names='violation20 maint_abs20 front_ticks20 disagreement20 cost_change20 gated_diff20 zone_ticks20 drive_abs20'.split()
                vals.update({k:torch.stack(v).mean(0) for k,v in zip(names,zip(*net.probe15.use20))})
            vals.update(temporal(s,y,b['x'][:,10]))
            # Deterministic detection vs probability mass from noisy paths.
            det=(r['x'][...,3]-b['x'][:,10:11,:,3])
            vals['detected_meanpath']=((det[:,1:].abs()>=.5)&(det[:,:-1].abs()>=.5)&(det[:,1:]*det[:,:-1]>0)).any(1).float()
            vals['onset_gap']=vals['onset_pred']-vals['onset_rate']
            vals['onset_noise_gap']=vals['onset_pred']-vals['detected_meanpath']
            for j in (5,10,15,20):
                vals['v_bias'+str(j)]=(r['x'][:,:j,:,3]-y[:,:j,:,3]).mean(1)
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
            # V21 new endpoint has a competing empty mark. Do not use V20 Foil slices.
            hit=event&risk
            if net.probe15.ref=='dual':
                use,before,after=[torch.stack(seq,1) for seq in zip(*net.probe15.trace22)]
                vals['fallback_fraction']=use.mean(1)
                label=q['series'][:,11:30].clamp_min(0).long()
                for nm,prob in [('pre',before),('exec',after)]:
                    mass=prob[:,1:].gather(3,label[...,None]).squeeze(-1)
                    vals[nm+'_at_event']=(mass*hit).sum(1)
            if net.probe15.surf in ('level','pulse'):
                w,amp=[torch.stack(z,1) for z in zip(*net.probe15.amp22)]
                vals['activation22']=w.mean(1);vals['change22']=amp.mean(1)
            g['stable_risk']=valid&obs[:,-1]&~hit.any(1)
            g['confirmed']=valid&hit.any(1)
            g['mobile_confirmed']=g['confirmed']&q['mobile17']
            g['exit_open']=valid&(hit&(q['series'][:,11:30]==0)).any(1)
            g['exit_new']=valid&(hit&(q['series'][:,11:30]>0)).any(1)
            g['exit_early']=valid&hit[:,:10].any(1)
            g['exit_both']=g['exit_early']&q['mobile17']
            g['risk19']=valid&(obs[:,-1]|hit.any(1))
            if net.probe15.ref in ('dual','forced'):
                hz=torch.stack(log17,1).sigmoid()
                surv=(1-hz).cumprod(1)
                wt=hz*torch.cat([torch.ones_like(hz[:,:1]),surv[:,:-1]],1)
                p0=(wt*torch.stack([u[...,0] for u,_ in marks17],1)).sum(1)
                pn=1-surv[:,-1]-p0
                vals['brier_open']=(p0-g['exit_open'].float()).square()
                vals['brier_new']=(pn-g['exit_new'].float()).square()
                vals['brier_three']=vals['brier_open']+vals['brier_new']+(surv[:,-1]-g['stable_risk'].float()).square()
                vals['p_open']=p0
                vals['p_new']=pn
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

            # Power and receptor diagnostics at t10, stratify before forecasting.
            xx=b['x'][:,10]
            t0=xx[...,2]
            rel=xx[:,0:1,:2]-xx[...,:2]
            u0=rel[...,0]*t0.cos()+rel[...,1]*t0.sin()
            c0=(t0-xx[:,0:1,2]).cos()
            gap0=u0-.5*(b['size'][...,0]+b['size'][:,0:1,0])
            g['tight20']=g['moving_front']&(gap0-2-1.2*xx[...,3]+xx[:,0:1,3]*c0-xx[...,3]<0)
            g['open20']=g['moving_front']&~g['tight20']
            g['zone20']=g['at_shared']&(xx[...,3]>1)&(xx[:,0:1,3]>1)
            if getattr(a,'panel','full')=='wide':
                from tf20.panel import sample_id
                g['random20']=valid&torch.tensor([sample_id(s)<.10 for s in b['sid']],device=dev)[:,None]
            g['same10']=g['exit_early']
            g['open10']=g['exit_early']&g['exit_open']
            g['new10']=g['exit_early']&g['exit_new']
            # Keep legacy comparison eligibility separate from first-exit windows.
            ev20,risk20,_=event20(q,b,19)
            g['contest_early']=valid&aligned.labels(q,b,ev20,risk20)[-1]&(ev20&risk20)[:,:10].any(1)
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
            # Fixed draws, fixed axes and fixed batch for all primary arms. No selecting a winner on val.
            if getattr(a,'fixed20',False):
                for factor,tag in ((.5,'50'),(.75,'75')):
                    alt=rollout(net,sampled,10,20,noise=noise.flatten(0,1)*factor)['x'].unflatten(0,(a.samples,B))
                    vals['energy'+tag]=measures(r['x'],y,r['pre'],mask,alt)['energy']
                    z=temporal(alt,y,b['x'][:,10])
                    for nm in ('onset_ibs_mc_corrected','onset_false_mass','onset_miss_mass','onset_pred'):
                        vals[nm+tag]=z[nm]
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
                            if nm.endswith('_at_event') and group not in ('confirmed','mobile_confirmed','exit_open','exit_new','open10','new10'):row[2+jj]=float('nan')
                            if nm in ('p_open','p_new','brier_open','brier_new','brier_three') and group!='risk19':row[2+jj]=float('nan')
                        for jj,nm in enumerate(vals):
                            if ((nm.startswith(('mark_','closest_')) or nm in ('joint_true19','time_mass19')) and group not in ('confirmed','mobile_confirmed','reachable','exit_open','exit_new','exit_early','exit_both')) or (nm in ('joint19','soft_event19','time_joint19','time_ibs19','mass_error19') and group!='risk19'):row[2+jj]=float('nan')
                        for jj,nm in enumerate(vals):
                            if nm in ('post1_5_ade','post6_10_ade') and group not in ('same10','open10','new10') and not nm.startswith(group+'_'):row[2+jj]=float('nan')
                        wr.writerow([key,group,int(row[0]),int(row[1]),*[float(v) if (row[1] or not k.startswith(('task_','anchor_hit','nearest_hit'))) and (not k.startswith('reset_') or group=='risk'+re.search(r'[0-9]+$',k).group()) else '' for k,v in zip(vals,row[2:])]])
        if wr is None:raise RuntimeError('No rows')

def run(a):
    if a.ref not in ('dual','forced','base','direct','refresh','bridge','hold','pin'):raise ValueError('unsupported study arm')
    if a.ref in ('clock','teacher'):raise ValueError('privileged eval only')
    check_source(a.data)
    if a.ref=='latent' and not a.latent:raise ValueError('need --latent')
    dev=setup(a.seed,a.device)
    meta=json.loads((Path(a.index)/'cohort.json').read_text())
    if meta['splits']['train']['assigned']['actors']==0 and a.ref not in ('base','pin','refresh','latent'):raise ValueError('No training references')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    train=data(a,'train',True);val=data(a,'val')
    net=build(a.ref,a.surface,a.hidden,a.jerk).to(dev)
    arm=a.ref+'-'+a.surface
    adapted=a.surface in ('pulse','level')
    parent='refresh-maint' if adapted else arm
    d,v=source(parent,a.seed)
    if a.splits!='val' or a.epochs!=12 or a.budget!=100:
        if adapted:raise ValueError('frozen adaptation requires canonical parent')
        d=None
    cfg=dict(vars(a),data_sha=manifest_hash(a.data),index_hash=meta['index_hash'],source=meta['source'],code_sha=code(22),
        updates=len(train)*a.epochs,params=sum(t.numel() for t in net.parameters()),parent=str(d) if d else None,
        fit_epochs=3 if adapted else 0 if d else a.epochs)
    if d:
        verify(d,v,cfg,parent,a.seed)
        ck=torch.load(d/'best.pt',map_location=dev,weights_only=True)
        result=net.load_state_dict(ck['state'],strict=False)
        assert not result.unexpected_keys
        missing={k for k in net.state_dict() if (v==20 and k.startswith('probe15.open21.')) or (adapted and k.startswith('probe15.adapt22.'))}
        assert set(result.missing_keys)==missing
        cfg['parent_epoch']=int(ck['epoch'])
    if adapted:
        if d is None:raise ValueError('missing parent')
        net.requires_grad_(False)
        net.probe15.adapt22.requires_grad_(True)
        opt=torch.optim.Adam(net.probe15.adapt22.parameters(),lr=.003)
    else:opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    cfg['fit_updates']=cfg['fit_epochs']*len(train)
    dump(out/'config.json',cfg)
    best=math.inf if not d or adapted else float(json.loads((d/'done.json').read_text())['val'])
    if d and not adapted:torch.save(dict(state=net.state_dict(),epoch=ck['epoch']),out/'best.pt')
    for epoch in range(cfg['fit_epochs']):
        start=time.time();net.train()
        steps=1 if not adapted and epoch<a.warmup else a.horizon
        wait_s=0.;stamp=time.perf_counter();checks=0
        for raw in train:
            wait_s+=time.perf_counter()-stamp
            b,q,logits=prepare(net,move(raw,dev))
            loss,_=train_loss(net,b,10,steps,'measurement')
            if logits is not None and a.ref!='unsup':loss=loss+a.ce*auxiliary(logits,q['target'])
            loss=loss+a.event_weight*event_loss(net,q,b)
            opt.zero_grad(set_to_none=True);loss.backward()
            # Prevent scaling the motion gradient when only the open CE head has a large norm.
            core=[p for name,p in net.named_parameters() if not name.startswith('probe15.open21.')]
            torch.nn.utils.clip_grad_norm_(core,5.,error_if_nonfinite=True)
            if a.ref=='dual':torch.nn.utils.clip_grad_norm_(net.probe15.open21.parameters(),5.,error_if_nonfinite=True)
            opt.step()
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
        if (adapted and epoch==2) or (not adapted and scoreval<best):
            best=scoreval;torch.save(dict(state=net.state_dict(),epoch=epoch+1),out/'best.pt')
    # Retain final weights for matched-epoch diagnostics, separately from val selection.
    if cfg['fit_epochs']:torch.save(dict(state=net.state_dict(),epoch=cfg['fit_epochs']),out/'last.pt')
    if adapted:
        for name,w in ck['state'].items():assert torch.equal(w,net.state_dict()[name])
        print('adapter',net.probe15.adapt22.weight.tolist(),flush=True)
    ck=torch.load(out/'best.pt',map_location=dev,weights_only=True)
    net.load_state_dict(ck['state']);net.eval()
    # A short list of interventions; semantics and scale are compared separately.
    trials=[(a.ref,a.surface)]
    if a.replay:
        if arm=='dual-maint':trials.extend([('dual','openonly'),('dual','newonly'),('dual','rescue'),('forced','maint')])
        if arm=='dual-rescue':trials.append(('dual','maint'))
        if adapted:trials.extend([('refresh','disabled'),('refresh','level' if a.surface=='pulse' else 'pulse')])
    durations={}
    for split in a.splits.split(','):
        dl=data(a,split)
        for ref,surf in trials:
            net.probe15.contextual18=a.ref in ('contextual','split','rule','prior','soft')
            net.probe15.prior20=a.ref=='prior'
            a.fixed20=(ref,surf)==(a.ref,a.surface)
            net.probe15.ref=ref;net.probe15.surf=surf
            t0=time.perf_counter()
            score(net,dl,dev,a,out/f'{split}__{ref}-{surf}.csv')
            durations[f'{split}__{ref}-{surf}']=time.perf_counter()-t0
    dump(out/'done.json',dict(score_seconds=durations,score_peak_mb=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None,epoch=ck['epoch'],val=best,trials=trials))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','index','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--ref',required=True);p.add_argument('--surface',default='off')
    p.add_argument('--panel',choices=['full','wide'],default='full')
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
