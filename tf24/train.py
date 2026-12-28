import torch,itertools,sys,json,time,os
import pandas as pd,numpy as np
from pathlib import Path
from types import SimpleNamespace
from taskflow.model import train_loss,rollout
from taskflow.common import setup,move,manifest_hash
from taskflow.fast_eval import duplicate
from taskflow.physics import inverse_target
from tf22.experiment import data,prepare,event_loss
from tf23.model import objectives
from .model import classifier,build
from .score import score
from .config import *

def gradients(m,motion,hazard,op):
    parts={'acc':(m.head[-1].weight,0),'curv':(m.head[-1].weight,1),'context':(m.context[0].weight,None),
           'time':(m.probe15.rate[-1].weight,None),'open':(m.probe15.open21[-1].weight,None)}
    blocks=[v for v,_ in parts.values()]
    def get(f):
        values=torch.autograd.grad(f,blocks,retain_graph=True,allow_unused=True)
        return [torch.zeros_like(b) if v is None else v for b,v in zip(blocks,values)]
    out={}
    for (k,(_,i)),v,h,o in zip(parts.items(),get(motion),get(hazard),get(op)):
        if i is not None:v,h,o=v[i],h[i],o[i]
        cos=lambda x:float(torch.nn.functional.cosine_similarity(v.flatten(),x.flatten(),dim=0))
        out[k]=[float(v.norm()),float(h.norm()),float(o.norm()),cos(h),cos(o)]
        if m.probe15.arm=='cut' and k in ('acc','curv','context'):assert out[k][1]==0.
    return out

@torch.no_grad()
def check(m,b,arm):
    m.eval()
    r=rollout(m,b,10,20)
    assert torch.isfinite(r['x']).all()
    _,ego,_,_=inverse_target(b['x'][:,10:30,0],b['x'][:,11:31,0])
    short=dict(b,x=b['x'][:,:11],valid=b['valid'][:,:11])
    torch.testing.assert_close(rollout(m,short,10,20,ego_actions=ego)['x'],r['x'])
    if arm in CONTROL:
        # Intervene ONLY on the otherwise discarded longitudinal parent mean and scale.
        def zero(layer,args,y):
            v=y.clone();v[...,0]=0
            if v.size(-1)==4:v[...,2]=0
            return v
        hooks=[x.register_forward_hook(zero) for x in (m.head,m.probe15.res)]
        try:torch.testing.assert_close(rollout(m,b,10,20)['x'],r['x'])
        finally:
            for h in hooks:h.remove()
        m.probe15.monitor20=True;m.probe15.use20=[]
        rollout(m,b,10,20)
        m.probe15.monitor20=False
        if arm not in ('instant','reactive'):torch.testing.assert_close(m.track24[0][0],m.track24[-1][0])
        # At fixed inputs, no free longitudinal logit may survive these identities.
        assert not m.task_bounds
        for d in m.track24:
            torch.testing.assert_close(d[10],d[12]-d[5]+d[7]+d[9])
            assert ((d[3]>0)|(d[4]==0)).all()
        assert all((d[5]>=0).all() for d in m.track24)
        assert all((d[3]<=1.00001).all() for d in m.track24)
        assert torch.allclose(m.track24[0][2],m.track24[-1][2])

def calibrate(m,train,out,smoke):
    # Compare scale-only heads with a common frozen mean and identical draws.
    m.eval().requires_grad_(False)
    m.follow24.calibration=torch.nn.ParameterDict({k:torch.nn.Parameter(torch.zeros(3,device='cuda')) for k in ('fixedScale','varyingScale')})
    params=m.follow24.calibration;opt=torch.optim.Adam(params.parameters(),lr=.03)
    gen=torch.Generator(device='cuda').manual_seed(2407)
    for j,raw in enumerate(train):
        b,_,_=prepare(m,move(raw,'cuda'));y=b['x'][:,11:31];B,_,N=y.shape[:3]
        ok=b['valid'][:,10:31].all(1);ok[:,0]=False
        d=duplicate(b,2)
        d['reset_uniform']=torch.rand(2*B,N,device='cuda',generator=gen)
        d['mark_uniform']=torch.rand(2*B,N,device='cuda',generator=gen)
        eps=torch.randn(2*B,20,N,2,device='cuda',generator=gen)
        opt.zero_grad(set_to_none=True)
        for k in ('fixedScale','varyingScale'):
            m.follow24.test=k
            x1,x2=rollout(m,d,10,20,noise=eps)['x'].chunk(2)
            dist=lambda x,y:(x[...,:2]-y[...,:2]).norm(dim=-1)
            e=.5*(dist(x1,y)+dist(x2,y)-dist(x1,x2))
            loss=(e*ok[:,None]).sum()/(20*ok.sum().clamp_min(1))
            loss.backward()
        params['fixedScale'].grad[1:]=0
        torch.nn.utils.clip_grad_norm_(params.parameters(),2.,error_if_nonfinite=True);opt.step()
        if smoke and j>=1:break
    m.follow24.test='normal'
    dump(out/'scale.json',{k:v.tolist() for k,v in params.items()})

def run(arm,seed,out,smoke):
    d=parent(seed);start=time.time()
    c=read(d/'config.json');a=SimpleNamespace(**c)
    assert a.seed==seed and a.ref=='dual' and a.surface=='maint' and a.code_sha==code(22)
    a.data=str(HOME/'data/womd_v11_matched');a.index=str(R/'index15')
    assert manifest_hash(a.data)==a.data_sha and read(Path(a.index)/'cohort.json')['index_hash']==a.index_hash
    a.workers=0 if smoke else int(os.getenv('WORKERS','1'))
    dev=setup(seed,'cuda')
    train=data(a,'train',True);val=data(a,'val')
    assert c['train_ids_sha']==a.train_ids_sha
    if arm in GRAD:
        m=classifier(a,arm).to(dev)
        opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
    else:
        weights=torch.load(d/'best.pt',map_location='cpu',weights_only=True)['state']
        m=build(a,arm,weights).to(dev)
        opt=torch.optim.AdamW(m.follow24.parameters(),lr=.002)
    p=m.probe15
    b,_,_=prepare(m,move(next(iter(data(a,'val'))),dev))
    check(m,b,arm)
    print('preflight OK',arm,seed,flush=True)
    setup(seed+23000,'cuda')
    epochs=1 if smoke else 12 if arm in GRAD else 8
    for epoch in range(epochs):
        m.train()
        if arm in CONTROL:p.eval()
        steps=1 if arm in GRAD and epoch<a.warmup and not smoke else 20
        stats=[]
        for j,raw in enumerate(train):
            opt.zero_grad(set_to_none=True)
            b,q,_=prepare(m,move(raw,dev))
            motion,info=train_loss(m,b,10,steps,'measurement')
            loss=motion
            if arm in GRAD and steps>1:
                hz,op=objectives(p,q,b)
                if j in (0,61,122):
                    torch.testing.assert_close(hz+op,event_loss(m,q,b))
                    torch.testing.assert_close(torch.stack(p.rawopen,1),torch.stack(p.null21,1))
                    rec=gradients(m,motion,a.event_weight*hz,a.event_weight*op)
                    with (out/'grad.jsonl').open('a') as f:print(json.dumps(dict(epoch=epoch+1,batch=j,values=rec)),file=f)
                loss=motion+a.event_weight*(hz+op)
            loss.backward()
            core=[v for k,v in m.named_parameters() if v.requires_grad and not k.startswith('probe15.open21.')]
            norm=torch.nn.utils.clip_grad_norm_(core,5.,error_if_nonfinite=True)
            if arm in GRAD:torch.nn.utils.clip_grad_norm_(p.open21.parameters(),5.,error_if_nonfinite=True)
            opt.step();stats.append([info['motion'],float(norm)])
            if smoke and j==1:break
        log=dict(epoch=epoch+1,motion=float(np.mean(stats,0)[0]),clip=float((np.asarray(stats)[:,1]>5).mean()),sec=time.time()-start)
        with (out/'train.jsonl').open('a') as f:print(json.dumps(log),file=f)
        print(log,flush=True)
    if arm in CONTROL:
        for key,w in weights.items():assert torch.equal(w,m.state_dict()[key].cpu()),key
        check(m,b,arm)
        if arm=='bridge':calibrate(m,train,out,smoke)
    torch.save(dict(state=m.state_dict(),epoch=epochs),out/'last.pt')
    m.eval()
    for test in trials(arm):
        if arm in CONTROL:m.follow24.test=test
        a.fixed20=test=='normal'
        path=out/(test+'.csv')
        score(m,itertools.islice(val,1) if smoke else val,dev,a,path)
        z=pd.read_csv(path,dtype={'key':str})
        assert np.isfinite(z[['ade','energy','jerk']]).all().all()
        if not smoke:assert len(z[z.group=='all'])==459 and z[z.group=='all'].actors.sum()==7330
        z.to_csv(str(path)+'.gz',index=False,compression={'method':'gzip','compresslevel':3})
        path.unlink()
    dump(out/'done.json',dict(arm=arm,seed=seed,signature=signature(arm,seed),code=code(24),epochs=epochs,smoke=smoke,
        train_sha=a.train_ids_sha,elapsed=time.time()-start,peak_mb=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),bool(int(sys.argv[4])))
