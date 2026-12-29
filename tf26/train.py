import os,sys,time,itertools
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from taskflow.model import train_loss,rollout
from taskflow.physics import inverse_target
from taskflow.common import setup,move
from taskflow.fast_eval import duplicate
from tf22.model import prepare,event_targets
from tf21.experiment import data,measures
from tf21.model import temporal
from tf22.risk import gaps,key
from .config import *
from .model import build,event_nll

def batch(net,raw):
    b,q,_=prepare(net,move(raw,'cuda'))
    b['initial26']=q['series'][:,10]
    b['stable26']=(q['series'][:,8:11]==b['initial26'][:,None]).all(1)
    b['eligible26']=b['stable26']&(b['initial26']>0)&b['valid'][:,10]
    b['eligible26'][:,0]=False
    return b,q

@torch.no_grad()
def check(net,b,init):
    net.eval()
    h=net.head26
    r=rollout(net,b,10,20)
    assert torch.isfinite(r['x']).all()
    if h.arm in EVENT:
        assert len(h.law)==19
        torch.testing.assert_close(torch.stack(h.law).exp().sum(-1),torch.ones_like(torch.stack(h.law)[...,0]))
    _,act,_,_=inverse_target(b['x'][:,10:30,0],b['x'][:,11:31,0])
    prefix=dict(b,x=b['x'][:,:11],valid=b['valid'][:,:11])
    other=rollout(net,prefix,10,20,ego_actions=act)
    torch.testing.assert_close(r['x'],other['x'])
    torch.testing.assert_close(rollout(net,prefix,10,1,ego_actions=-act)['mu'][:,0,1:],r['mu'][:,0,1:])
    if init:
        original=h.arm
        h.arm='strong' if original in PLAN or original=='strong' else 'offset'
        try:torch.testing.assert_close(rollout(net,b,10,20)['x'],r['x'])
        finally:h.arm=original

@torch.no_grad()
def evaluate(net,dl,test,smoke):
    net.eval()
    h=net.head26
    h.test=test
    rng=torch.Generator(device='cuda').manual_seed(17)
    ur=torch.Generator(device='cuda').manual_seed(2601)
    scale={'raw':(1.,1.),'aHalf':(.5,1.),'kHalf':(1.,.5),'quarter':(.25,.25)}.get(test,(.5,.5))
    rows=[]
    for raw in itertools.islice(dl,1 if smoke else None):
        b,q=batch(net,raw)
        y=b['x'][:,11:31]
        valid=b['valid'][:,10:31].all(1)
        valid[:,0]=False
        B,N=valid.shape
        h.record=True
        r=rollout(net,b,10,20)
        h.record=False
        law=h.law
        diag=h.diag
        d=duplicate(b,8)
        noise=torch.randn(8,B,20,N,2,device='cuda',generator=rng)
        d['uniform26']=torch.rand(8*B,19,N,generator=ur,device='cuda')
        s=rollout(net,d,10,20,noise=(noise*noise.new_tensor(scale)).flatten(0,1))['x'].unflatten(0,(8,B))
        vals=measures(r['x'],y,r['pre'],valid[:,None].expand(-1,20,-1),s)
        vals.update(temporal(s,y,b['x'][:,10]))
        ev,risk,vis=event_targets(q,b,19)
        hit=ev&risk
        new=(hit&(q['series'][:,11:30]>0)).any(1)
        lead=(q['anchor']==1)&(b['x'][:,10,:,3]>1)
        g={'all':valid,'moving_front':valid&lead,'exit_new':valid&new,'exit_open':valid&hit.any(1)&~new,
           'stable':valid&vis[:,-1]&~hit.any(1),'risk19':valid&(vis[:,-1]|hit.any(1)),
           'riskXY':valid&b['valid'][:,10:31,0].all(1)[:,None]}
        x=b['x'][:,10]
        gap=((x[:,0:1,:2]-x[...,:2])*torch.stack([x[...,2].cos(),x[...,2].sin()],-1)).sum(-1)-.5*(b['size'][...,0]+b['size'][:,0:1,0])
        g['tight20']=g['moving_front']&(gap-2-2.2*x[...,3]+x[:,0:1,3]*(x[...,2]-x[:,0:1,2]).cos()<0)
        g['ego_risk']=g['risk19']&lead
        if law:
            p=torch.stack(law,1).exp()
            surv=p[...,0].cumprod(1)
            inc=torch.cat([torch.ones_like(surv[:,:1]),surv[:,:-1]],1)[...,None]*p[...,1:]
            outcome=torch.stack([~hit.any(1),hit.any(1)&~new,new],-1).float()
            pr=torch.cat([surv[:,-1,:,None],inc.sum(1)],-1)
            torch.testing.assert_close(pr.sum(-1),torch.ones_like(pr[...,0]),rtol=1e-5,atol=1e-5)
            vals['exit_brier']=(pr-outcome).square().sum(-1)
            vals['exit_ibs']=((1-surv)-hit.float().cummax(1).values).square().mean(1)
            vals['p_new']=pr[...,2]
            vals['p_open']=pr[...,1]
            vals['true_new']=outcome[...,2]
            vals['true_open']=outcome[...,1]
            if h.sampled:
                # Actual first-exit frequencies over independent trajectories. Finite-S
                # correction for categorical and cumulative-time Brier scores.
                draws=torch.stack(h.sampled,1).unflatten(0,(8,B))
                end=draws.sum(2)
                assert (end.sum(-1)<=1).all()
                pred=end.mean(0)
                pred=torch.cat([1-pred.sum(-1,keepdim=True),pred],-1)
                cdf=draws.sum(-1).cumsum(2).mean(0)
                vals['mc_brier']=((pred-outcome).square()-pred*(1-pred)/7).sum(-1)
                vals['mc_ibs']=((cdf-hit.float().cummax(1).values).square()-cdf*(1-cdf)/7).mean(1)
        if diag:
            for k,w in zip(('rec','response_abs','pulse_abs','event_abs','switch'),torch.stack(diag,1).mean(1).unbind(-1)):vals[k]=w
        yy=y.cpu().numpy()
        def clearance(u):
            a=torch.as_tensor(gaps(yy,u,b['size'].cpu().numpy()),device=y.device)
            return a.masked_fill(~valid[:,1:],1e4).amin(1)
        obs=clearance(yy)
        sim=clearance(r['x'].cpu().numpy())
        vals['gap_mae']=(obs-sim).abs()[:,None].expand_as(valid)
        vals['cost_mae']=((2-obs).relu()-(2-sim).relu()).abs()[:,None].expand_as(valid)
        vals['miss2']=((obs<=2)&(sim>2)).float()[:,None].expand_as(valid)
        vals['false2']=((obs>2)&(sim<=2)).float()[:,None].expand_as(valid)
        mat=torch.stack(list(vals.values()),-1).double()
        w=torch.stack(list(g.values()),1).double()
        count=w.sum(-1)
        value=torch.cat([count[...,None],(w@mat)/count[...,None].clamp_min(1)],-1).cpu().numpy()
        assert np.isfinite(value).all()
        for sid,frame in zip(b['sid'],value):
            for group,row in zip(g,frame):
                if row[0]>0:rows.append([key(sid),group,*row])
    tab=pd.DataFrame(rows,columns=['key','group','actors',*vals])
    special={'riskXY':['cost_mae','gap_mae','miss2','false2'],'risk19':['exit_brier','exit_ibs','mc_brier','mc_ibs','p_new','p_open','true_new','true_open']}
    for group,ms in special.items():
        mask=tab.group.isin([group,'ego_risk'] if group=='risk19' else [group])
        tab.loc[~mask,[m for m in ms if m in tab]]=np.nan
    return tab

def run(arm,seed,phase,out,smoke):
    begin=time.time()
    cfg=read(parent(seed,'offset')/'config.json')
    a=SimpleNamespace(**cfg)
    a.data=str(D)
    a.index=str(INDEX)
    a.workers=0 if smoke else int(os.getenv('WORKERS','1'))
    setup(seed,'cuda')
    train=data(a,'train',True)
    assert a.train_ids_sha==cfg['train_ids_sha']
    dl=data(a,phase)
    weights=torch.load(source(seed)/'last.pt',map_location='cpu',weights_only=True)['state']
    net=build(a,arm,weights).cuda()
    head=net.head26
    b,_=batch(net,next(iter(dl)))
    check(net,b,True)
    if phase!='val':
        head.load_state_dict(torch.load(OUT/'val'/f'{arm}_{seed}'/'head.pt',map_location='cpu',weights_only=True))
    elif arm not in BASE:
        setup(seed+23000,'cuda')
        opt=torch.optim.AdamW(head.parameters(),lr=.002)
        for epoch in range(1 if smoke else 4):
            net.eval()
            head.train()
            log=[]
            for raw in itertools.islice(train,2 if smoke else None):
                b,q=batch(net,raw)
                opt.zero_grad(set_to_none=True)
                loss,_=train_loss(net,b,10,20,'measurement')
                aux=event_nll(head.law,q,b) if arm in EVENT else loss.new_zeros(())
                (loss+.1*aux).backward()
                norm=torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                log.append([float(loss),float(aux),float(norm)])
            print('epoch',epoch+1,'motion,exit_nll,grad',np.mean(log,axis=0),flush=True)
        for k,v in weights.items():assert torch.equal(net.state_dict()[k].cpu(),v),k
    check(net,b,False)
    if phase=='val':torch.save(head.state_dict(),out/'head.pt')
    names=[]
    for t in trials(arm,phase):
        df=evaluate(net,dl,t,smoke)
        block=df[df.group=='all'].set_index('key').sort_index()
        if not smoke:
            assert block.index.is_unique and len(block)>0
            if phase=='val':
                assert len(block)==459 and block.actors.sum()==7330
                if arm in BASE and t in ('normal','raw'):
                    ref=pd.read_csv(R/'round25/jobs'/f'{arm}_{seed}'/'normal.csv.gz',dtype={'key':str})
                    ref=ref[ref.group=='all'].set_index('key').sort_index()
                    assert block.index.equals(ref.index)
                    for j in ('ade','jerk','energy','onset_ibs_mc_corrected'):
                        v=j+'50' if j in ('energy','onset_ibs_mc_corrected') and t=='normal' else j
                        np.testing.assert_allclose(block[j],ref[v],rtol=2e-4,atol=2e-5)
        dst=out/f'{t}.csv.gz'
        df.to_csv(dst,index=False,float_format='%.9g')
        names.append(dst)
        print('eval',t,len(block),flush=True)
    if phase=='val':names.append(out/'head.pt')
    dump(out/'done.json',dict(arm=arm,seed=seed,phase=phase,smoke=smoke,code=code(26),
         signature=signature(arm,seed,phase),files={p.name:digest(p) for p in names},
         elapsed=time.time()-begin,peak_mb=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),bool(int(sys.argv[5])))
