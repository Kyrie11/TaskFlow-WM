"""Fit two longitudinal coefficient rows on a common frozen R20 trunk.
No cross-model changes to variance head, event predictor, or maintenance coefficients.
"""
from pathlib import Path
import os,json,hashlib
from types import SimpleNamespace
import pandas as pd,numpy as np,torch
from tf20.experiment import data,prepare,build
from taskflow.model import rollout,train_loss
from taskflow.common import move,setup
from tf20.report import boot
from tf20.factor import sha,key

@torch.no_grad()
def evaluate(net,a,mode,rows):
    net.eval()
    for raw in data(a,'val'):
        b,q,_=prepare(net,move(raw,'cuda')); x=b['x'][:,10]
        ok=b['valid'][:,10:31].all(1);ok[:,0]=False
        groups={'all':ok,'moving_front':ok&(q['anchor']==1)&(x[...,3]>1),'moving_change':ok&(q['group']==2)&(x[...,3]>1)}
        trials=[mode,'maint']+(['speed','reverse'] if mode=='impact' else ['impact','speed'] if mode=='bound' else [])
        for s in trials:
            net.probe15.surf=s
            y=rollout(net,b,10,20)['x'];truth=b['x'][:,11:31]
            err=(y[...,:2]-truth[...,:2]).norm(dim=-1).mean(1)
            v=(y[...,3]-truth[...,3]).abs().mean(1)
            for g,m in groups.items():
                e=(torch.stack([err,v],-1)*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)
                for i in m.any(-1).nonzero().flatten().tolist():rows.append([key(b['sid'][i]),g,mode,s,*e[i].tolist()])
def run():
    r=Path(os.environ['TF_HOME'])/'runs'
    parent=r/'round20/matched/jobs/main/prior-maint_17'
    cfg=json.loads((parent/'config.json').read_text())
    assert cfg['code_sha']==sha('tf20') and cfg['ref']=='prior' and cfg['surface']=='maint'
    assert cfg['data_sha']==hashlib.sha256((Path(cfg['data'])/'manifest.json').read_bytes()).hexdigest()
    out=r/'round21/frozen';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mode in ['speed','impact','bound']:
        a=SimpleNamespace(**cfg);a.workers=1
        setup(a.seed,'cuda')
        net=build(a.ref,mode,a.hidden,a.jerk).cuda()
        weights=torch.load(parent/'best.pt',map_location='cuda',weights_only=True)['state']
        net.load_state_dict(weights)
        net.requires_grad_(False)
        coef=net.probe15.coef
        # Ensure identical start even if unused old rows were nonzero.
        with torch.no_grad():
            for w in coef.parameters():w[:2].zero_()
        coef.requires_grad_(True)
        opt=torch.optim.Adam(coef.parameters(),lr=.0005)
        train=data(a,'train',True)
        assert a.train_ids_sha==cfg['train_ids_sha']
        net.eval() # Disable detached auxiliary training heads. Gradients through motion remain enabled.
        for epoch in range(3):
            for batch in train:
                b,_,_=prepare(net,move(batch,'cuda'))
                loss,_=train_loss(net,b,10,20,'measurement')
                opt.zero_grad(set_to_none=True);loss.backward()
                for w in coef.parameters():w.grad[2:].zero_()
                torch.nn.utils.clip_grad_norm_(coef.parameters(),5.,error_if_nonfinite=True);opt.step()
            print(mode,epoch+1,flush=True)
        for name,w in net.state_dict().items():
            if name.startswith('probe15.coef.'):assert torch.equal(w[2:],weights[name][2:])
            else:assert torch.equal(w,weights[name])
        torch.save(coef.state_dict(),out/(mode+'.pt'))
        evaluate(net,a,mode,rows)
    df=pd.DataFrame(rows,columns='key group arm trial ade speed'.split())
    df.to_csv(out/'frozen_scene.csv',index=False)
    result=[]
    for g,t in df.groupby('group'):
        for m in ['ade','speed']:
            z=t.pivot(index='key',columns=['arm','trial'],values=m)
            for arm in ('impact','bound'):np.testing.assert_allclose(z[arm,'maint'],z['speed','maint'],atol=2e-5)
            for k,l in [(('speed','speed'),('speed','maint')),(('impact','impact'),('speed','speed')),(('bound','bound'),('impact','impact')),(('bound','bound'),('bound','impact')),(('impact','impact'),('impact','reverse')),(('impact','impact'),('impact','speed'))]:
                diff=(z[k]-z[l]).values;result.append([g,m,'@'.join(k),'@'.join(l),len(diff),diff.mean(),*boot(diff)])
    pd.DataFrame(result,columns='group metric arm ref scenes delta lo hi'.split()).to_csv(out/'frozen21.csv',index=False)
if __name__=='__main__':run()
