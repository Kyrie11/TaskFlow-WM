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
from . import replay,focal
from tf24.train import calibrate
from taskflow.model import WorldModel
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
def check(m,b,arm,initial=True):
    m.eval()
    r=rollout(m,b,10,20)
    assert torch.isfinite(r['x']).all()
    _,ego,_,_=inverse_target(b['x'][:,10:30,0],b['x'][:,11:31,0])
    short=dict(b,x=b['x'][:,:11],valid=b['valid'][:,:11])
    torch.testing.assert_close(rollout(m,short,10,20,ego_actions=ego)['x'],r['x'])
    if arm in MAIN:
        m.probe15.monitor20=True;m.probe15.use20=[]
        r=rollout(m,b,10,20)
        m.probe15.monitor20=False
        if initial:
            # Equal to the strong parent at initialization, including sample scales.
            saved=m.decide
            from types import MethodType
            m.decide=MethodType(WorldModel.decide,m)
            try:
                orig=rollout(m,b,10,20)
                for key in ('mu','log','x'):torch.testing.assert_close(orig[key],r[key])
            finally:m.decide=saved
        for d in m.track25:
            assert (d[4].abs()<.561).all()
            assert (d[5]*(1-d[6])==0).all()
        if arm!='offset':torch.testing.assert_close(m.track25[0][0],m.track25[-1][0])
    if arm in REPLAY:
        from tf24.model import Follow
        from types import MethodType
        saved=m.follow24.forward
        m.follow24.forward=MethodType(Follow.forward,m.follow24)
        try:torch.testing.assert_close(rollout(m,b,10,20)['x'],r['x'])
        finally:m.follow24.forward=saved

def run(arm,seed,out,smoke):
    d=parent(seed,arm);start=time.time()
    c=read(d/'config.json');a=SimpleNamespace(**c)
    assert a.seed==seed and a.ref==kind(arm) and a.surface=='maint' and a.code_sha==code(22)
    a.data=str(HOME/'data/womd_v11_matched');a.index=str(R/'index15')
    assert manifest_hash(a.data)==a.data_sha and read(Path(a.index)/'cohort.json')['index_hash']==a.index_hash
    a.workers=0 if smoke else int(os.getenv('WORKERS','1'))
    dev=setup(seed,'cuda')
    train=data(a,'train',True);val=data(a,'val')
    assert c['train_ids_sha']==a.train_ids_sha
    if arm in GRAD:
        m=classifier(a).to(dev)
        opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
    else:
        src=source(seed,arm)
        meta=read(src/'done.json')
        assert meta['code']==code(24 if arm in REPLAY else 23)
        assert meta['train_sha']==c['train_ids_sha'] and meta['seed']==seed and not meta['smoke']
        cp=checkpoint(seed,arm)
        weights=torch.load(cp,map_location='cpu',weights_only=True)['state']
        if cp.name=='best.pt':
            # V23 verified the entire parent bit-for-bit. Only the 2x3 linear
            # adapter is new. Its six float32 values also live in done.json.
            assert arm in MAIN and meta['arm']=='jointAdapter'
            weights['probe15.extra.weight']=torch.tensor(meta['extra'],dtype=torch.float32)
            print('rebuilding frozen adapter from V22 + V23 coefficients',flush=True)
        m=(replay.restore if arm in REPLAY else build)(a,arm,weights).to(dev)
        opt=torch.optim.AdamW(m.follow24.parameters(),lr=.002)
    p=m.probe15
    b,_,_=prepare(m,move(next(iter(data(a,'val'))),dev))
    check(m,b,arm)
    print('preflight OK',arm,seed,flush=True)
    setup(seed+23000,'cuda')
    epochs=0 if arm in REPLAY+['strong'] else 1 if smoke else 12 if arm in GRAD else 4
    for epoch in range(epochs):
        m.train()
        if arm in MAIN:p.eval()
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
    if arm not in GRAD:
        for key,w in weights.items():assert torch.equal(w,m.state_dict()[key].cpu()),key
        check(m,b,arm,False)
        if arm=='strong':calibrate(m,train,out,smoke)
    if arm not in REPLAY:torch.save(dict(state=m.state_dict(),epoch=epochs),out/'last.pt')
    if arm=='goalRead':focal.run(m,val,out,smoke)
    if arm in MAIN:
        dump(out/'weights25.json',{k:v.detach().cpu().tolist() for k,v in m.follow24.named_parameters()})
    m.eval()
    for test in trials(arm):
        if arm not in GRAD:m.follow24.test=test
        a.fixed20=test=='normal'
        path=out/(test+'.csv')
        score(m,itertools.islice(val,1) if smoke else val,dev,a,path)
        z=pd.read_csv(path,dtype={'key':str})
        assert np.isfinite(z[['ade','energy','jerk']]).all().all()
        if not smoke:assert len(z[z.group=='all'])==459 and z[z.group=='all'].actors.sum()==7330
        if test=='normal' and not smoke and arm in REPLAY+['strong']:
            # On-disk equality for the three restored checkpoints.
            parent_table=pd.read_csv(source(seed,arm)/'normal.csv.gz',dtype={'key':str})
            for metric in ('ade','energy','jerk'):
                def by_key(df):return df[df.group=='all'].set_index('key')[metric].sort_index()
                pd.testing.assert_series_equal(by_key(z),by_key(parent_table),check_dtype=False,rtol=2e-4,atol=2.e-5)
        z.to_csv(str(path)+'.gz',index=False,compression={'method':'gzip','compresslevel':3})
        path.unlink()
    dump(out/'done.json',dict(arm=arm,seed=seed,signature=signature(arm,seed),code=code(25),epochs=epochs,smoke=smoke,
        train_sha=a.train_ids_sha,elapsed=time.time()-start,peak_mb=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),bool(int(sys.argv[4])))
