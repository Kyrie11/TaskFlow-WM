"""Alternating measurement on real WOMD; no extrapolation to I/O or concurrent jobs."""
import argparse,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from taskflow.common import setup,move,dump
from taskflow.model import rollout,train_loss
from taskflow.features_v11 import geometry
from taskflow.exposure_v12 import features
from tf16 import model as old
from . import model as new,fast
from .experiment import data

def main():
    p=argparse.ArgumentParser()
    for k in ('data','index','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();dev=setup(17,'cuda')
    opt=SimpleNamespace(**vars(a),ref='base',batch=32,seed=17,workers=0)
    t=time.perf_counter()
    dl=data(opt,'train',True)
    # Enrich benchmark batch for shared pairs without modifying the training population.
    idx=np.flatnonzero((dl.dataset.aux['role'][:,1:]%2==1).any(1))
    ii=np.unique(np.r_[idx[:32],np.arange(32)])
    if len(idx)>=32:ii=idx[:32]
    else:ii=np.r_[idx,np.setdiff1d(ii,idx)][:32]
    raw=move(torch.utils.data.default_collate([dl.dataset[int(i)] for i in ii]),dev)
    torch.cuda.synchronize()
    result=dict(gpu=torch.cuda.get_device_name(),load_init_s=time.perf_counter()-t,shared_rows=len(idx),batch=len(ii),modes={})
    x=raw['x'][:,10];valid=raw['valid'][:,10]
    g=geometry(x,valid,raw)[1];gate,phi=fast.zone(x,valid,raw,g,False)
    ex=features(x,valid,raw,'v12_exposure_pair')[...,32:]
    torch.testing.assert_close(gate,ex[...,13]);torch.testing.assert_close(phi,ex[...,8:10])
    result.update(gate=int(gate.sum()),nonzero=int((phi.abs()>0).sum()))
    for surf in ('off','linear','mem','zmask','zone'):
        m=old.build('base',surf,96,.02).to(dev);n=new.build('base',surf,96,.02).to(dev)
        with torch.no_grad():
            for layer in [m.probe15.coef,m.probe15.res[-1]]:
                layer.weight.normal_(0,.003);layer.bias.fill_(.01)
        missing,unexpected=n.load_state_dict(m.state_dict(),strict=False)
        assert all(k.startswith(('probe15.mark.','probe15.hazard.','probe15.goal.')) for k in missing) and not unexpected
        b=old.prepare(m,raw)[0];c=new.prepare(n,raw)[0]
        def once(model,b):
            model.zero_grad(set_to_none=True)
            loss,_=train_loss(model,b,10,10,'measurement');loss.backward()
            return loss.detach()
        with torch.no_grad():
            p1=rollout(m,b,10,10);p2=rollout(n,c,10,10)
            for k in ('mu','x','u'):torch.testing.assert_close(p1[k],p2[k],atol=2e-5,rtol=2e-5)
        torch.manual_seed(37);u=once(m,b);torch.manual_seed(37);v=once(n,c)
        torch.testing.assert_close(u,v,atol=2e-5,rtol=2e-5)
        worst=0.
        for name,w in m.named_parameters():
            grad=dict(n.named_parameters())[name].grad
            if w.grad is None:assert grad is None;continue
            torch.testing.assert_close(w.grad,grad,atol=5e-5,rtol=1e-4)
            worst=max(worst,float((w.grad-grad).abs().max()))
        secs=[[],[]]
        for j in range(8):
            for i in (j%2,1-j%2):
                torch.cuda.synchronize();t=time.perf_counter()
                once(*[(m,b),(n,c)][i]);torch.cuda.synchronize()
                secs[i].append(time.perf_counter()-t)
        orig,fast_s=np.median(secs,axis=1)
        rec=dict(old_s=orig,new_s=fast_s,ratio=orig/fast_s,grad_max=worst,x_max=float((p1['x']-p2['x']).abs().max()),seconds=secs)
        print(surf,rec,flush=True);result['modes'][surf]=rec
    dump(a.out,result)
if __name__=='__main__':main()
