import sys,time,json,gzip,shutil,itertools
from types import SimpleNamespace
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from taskflow.model import rollout,train_loss
from taskflow.physics import inverse_target
from taskflow.common import setup,move,manifest_hash
from tf22.experiment import data,prepare,event_loss
from .config import *
from .model import build,objectives,parent as original,branch
from .score import score
from . import focal

def gradients(m,motion,hazard,op):
    blocks=[m.head[-1].weight,m.probe15.res[-1].weight,m.context[0].weight,
            m.probe15.rate[-1].weight,m.probe15.open21[-1].weight]
    def grad(f):
        g=torch.autograd.grad(f,blocks,allow_unused=True,retain_graph=True)
        u=[a if a is not None else torch.zeros_like(b) for a,b in zip(g,blocks)]
        return [u[0][0],u[0][1],u[1][0],u[1][1],*u[2:]]
    rows={}
    for name,v,h,o in zip(['acc','curv','probeAcc','probeCurv','context','time','open'],grad(motion),grad(hazard),grad(op)):
        rows[name]=[float(v.norm()),float(h.norm()),float(o.norm()),float(F.cosine_similarity(v.flatten(),h.flatten(),dim=0))]
        if name not in ('time','open'):
            assert rows[name][2]==0.
            if m.probe15.arm!='joint':assert rows[name][1]==0.
        elif m.probe15.arm=='modular':assert rows[name][0]==0.
    return rows

@torch.no_grad()
def check(m,b,a,weights,arm):
    m.eval()
    orig=original(a.ref,a.surface,a.hidden,a.jerk).cuda().eval()
    orig.load_state_dict(m.state_dict() if weights is None else weights,strict=True)
    r=rollout(m,b,10,20)
    expected=rollout(orig,b,10,20)
    torch.testing.assert_close(r['x'],expected['x'],rtol=1.e-5,atol=1.e-5)
    if a.ref=='dual':
        p=m.probe15
        assert len(p.traces)==19
        probs=torch.stack([e[0] for e in p.marks],1)
        torch.testing.assert_close(probs.sum(-1),torch.ones_like(probs[...,0]),atol=2.e-6,rtol=0)
        h=torch.stack(p.traces,1).sigmoid()
        s=(1-h).cumprod(1)
        total=s[:,-1]+(F.pad(s[:,:-1],(0,0,1,0),value=1)*h).sum(1)
        torch.testing.assert_close(total,torch.ones_like(total),atol=3.e-6,rtol=0)
        # Exact comparison with V22 NewOnly on the same real history.
        if arm=='dual':
            p.test='new';orig.probe15.surf='newonly'
            torch.testing.assert_close(rollout(m,b,10,20)['x'],rollout(orig,b,10,20)['x'])
        p.test='branch'
        first=rollout(m,b,10,1)
        torch.testing.assert_close(first['mu'][:,0],r['mu'][:,0],atol=2.e-5,rtol=1.e-5)
        p.test='normal'
    _,ego,_,_=inverse_target(b['x'][:,10:30,0],b['x'][:,11:31,0])
    short={**b,'x':b['x'][:,:11],'valid':b['valid'][:,:11]}
    torch.testing.assert_close(rollout(m,short,10,20,ego_actions=ego)['x'],r['x'])

def run(arm,seed,out,smoke):
    assert arm in ARMS
    d=OLD/f'{parent(arm)}_{seed}';start=time.time()
    cfg=read(d/'config.json');a=SimpleNamespace(**cfg)
    assert a.seed==seed and a.code_sha==code(22) and a.ref+'-'+a.surface==parent(arm)
    a.data=str(HOME/'data/womd_v11_matched');a.index=str(R/'index15')
    assert a.data_sha==manifest_hash(a.data) and read(Path(a.index)/'cohort.json')['index_hash']==a.index_hash
    a.workers=0 if smoke else int(__import__('os').environ.get('WORKERS','1'))
    dev=setup(seed,'cuda');a.budget=25 if arm in LOW else 100
    train=data(a,'train',True);val=data(a,'val')
    if arm not in LOW:assert cfg['train_ids_sha']==a.train_ids_sha
    weights=None
    if arm not in GRAD+LOW:weights=torch.load(d/'best.pt',map_location='cpu',weights_only=True)['state']
    m=build(a,'carry' if arm=='resetCarry' else arm,weights).to(dev)
    if arm=='resetCarry':m.probe15.reset23=True
    # Independent preflight loader keeps the training shuffle untouched.
    raw=next(iter(data(a,'val')));b,q,_=prepare(m,move(raw,dev))
    check(m,b,a,weights,arm)
    setup(seed+23000,'cuda') # same post-init RNG stream across all trained arms
    print('preflight OK',arm,seed,flush=True)
    epochs=12 if arm in GRAD+LOW else 3 if arm in FROZEN else 0
    if smoke:epochs=min(epochs,1)
    if arm=='focal':focal.run(m,val,out,smoke)
    if epochs:
        p=m.probe15
        opt=torch.optim.Adam(p.extra.parameters(),lr=.003) if arm in FROZEN else torch.optim.AdamW(m.parameters(),lr=a.lr)
        for ep in range(epochs):
            m.train()
            steps=1 if ep<a.warmup and arm not in FROZEN and not smoke else 20
            totals=[]
            for it,raw in enumerate(train):
                opt.zero_grad(set_to_none=True)
                b,q,_=prepare(m,move(raw,dev))
                motion,info=train_loss(m,b,10,steps,'measurement')
                loss=motion
                if arm in GRAD and steps>1:
                    hz,op=objectives(p,q,b)
                    if it in (0,61,122):
                        torch.testing.assert_close(hz+op,event_loss(m,q,b))
                        diag=gradients(m,motion,a.event_weight*hz,a.event_weight*op)
                        with (out/'grad.jsonl').open('a') as fp:print(json.dumps(dict(epoch=ep+1,batch=it,values=diag)),file=fp)
                    loss=loss+a.event_weight*(hz+op)
                loss.backward()
                core=[v for n,v in m.named_parameters() if v.requires_grad and not n.startswith('probe15.open21.')]
                norm=torch.nn.utils.clip_grad_norm_(core,5.,error_if_nonfinite=True)
                if arm in GRAD:torch.nn.utils.clip_grad_norm_(p.open21.parameters(),5.,error_if_nonfinite=True)
                opt.step();totals.append((info['motion'],float(norm)))
                if smoke and it==1:break
            if arm in FROZEN:
                for k,w in weights.items():assert torch.equal(w,m.state_dict()[k].cpu()),k
            row=dict(epoch=ep+1,train_motion=float(np.mean(totals,0)[0]),clip_fraction=float((np.array(totals)[:,1]>5).mean()),elapsed=time.time()-start)
            with (out/'train.jsonl').open('a') as f:print(json.dumps(row),file=f)
            print(row,flush=True)
        torch.save(dict(state=m.state_dict(),epoch=epochs),out/'last.pt')
    m.eval()
    if arm!='focal':
        for test in TESTS.get(arm,'normal').split():
            m.probe15.test=test
            a.fixed20=test=='normal' or test in ('new','branch','both','drop','reverse')
            path=out/(test+'.csv')
            score(m,itertools.islice(val,1) if smoke else val,dev,a,path)
            with path.open('rb') as f,gzip.open(str(path)+'.gz','wb',compresslevel=3) as g:shutil.copyfileobj(f,g)
            path.unlink()
    dump(out/'done.json',dict(signature=fingerprint(arm,seed),code=code(23),seed=seed,arm=arm,epochs=epochs,
        parent=parent(arm),parent_epoch=read(d/'done.json')['epoch'] if weights is not None else None,
        train_sha=a.train_ids_sha,smoke=smoke,scenes=a.train_scenes,elapsed=time.time()-start,
        extra=m.probe15.extra.weight.detach().tolist() if arm in FROZEN else None,peak_mb=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),bool(int(sys.argv[4])))
