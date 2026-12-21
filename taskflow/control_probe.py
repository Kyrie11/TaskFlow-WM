"""Compare history-only state estimators and optional offline feasible trajectory fit.
No change to training inputs/checkpoints. Offline fit is diagnostic, not online input.
"""
import argparse,collections
import numpy as np
import torch
from .common import setup,loader,move,dump,manifest_hash
from .physics import inverse_target,step,wrap,bounds,decode
from .features import unit


def causal_state(hist,valid,kind='velocity'):
    # Last W observations only. Fit on contiguous suffix; no future, no gap bridging.
    x=hist[:,-1].clone();w=hist.shape[1];dt=.1
    t=torch.arange(1-w,1,device=x.device,dtype=x.dtype)*dt
    m=valid.flip(1).long().cumprod(1).flip(1).bool();count=m.sum(1);weight=m.to(x.dtype)
    # Fit v(t)=v0+a*t; pose alternative fits projected p(t)=p0+v*t+.5*a*t^2.
    design=torch.stack((torch.ones_like(t),t),-1) if kind=='velocity' else torch.stack((torch.ones_like(t),t,.5*t*t),-1)
    y=hist[...,3] if kind=='velocity' else ((hist[...,:2]-x[:,None,:,:2])*unit(x[:,None,:,2])).sum(-1)
    mat=torch.einsum('btn,ti,tj->bnij',weight,design,design);rhs=torch.einsum('btn,ti,btn->bni',weight,design,y)
    beta=torch.linalg.solve(mat+1e-6*torch.eye(design.shape[-1],device=x.device),rhs[...,None]).squeeze(-1)
    ok=count>=(3 if kind=='velocity' else 4);vv=beta[...,0] if kind=='velocity' else beta[...,1];aa=beta[...,1] if kind=='velocity' else beta[...,2]
    x[...,3]=torch.where(ok,vv.clamp_min(0),x[...,3]);x[...,4]=torch.where(ok,aa.clamp(-6,4),x[...,4])
    # Heading slope from trailing window, wrap relative to latest observation.
    dy=wrap(hist[...,2]-x[:,None,:,2]);D=torch.stack((torch.ones_like(t),t),-1);mat=torch.einsum('btn,ti,tj->bnij',weight,D,D);rhs=torch.einsum('btn,ti,btn->bni',weight,D,dy)
    yawrate=torch.linalg.solve(mat+1e-6*torch.eye(2,device=x.device),rhs[...,None]).squeeze(-1)[...,1]
    x[...,5]=torch.where(ok&(x[...,3]>=1),(yawrate/x[...,3].clamp_min(1)).clamp(-.22,.22),x[...,5]);return x


def inverse_measurement_target(x,y):
    """Invert the implemented discrete step in feasible support, not raw actuator truth.
    Bisection for monotone final speed (including stops); yaw is affine in endpoint
    curvature before wrapping, given fixed acceleration and speed trajectory.
    """
    lo,hi=bounds(x);l=lo[...,0];r=hi[...,0];k=x[...,5]
    for _ in range(18):
        a=(l+r)/2;pred=step(x,torch.stack((a,k),-1));less=pred[...,3]<y[...,3];l=torch.where(less,a,l);r=torch.where(less,r,a)
    a=(l+r)/2;kl=lo[...,1];kh=hi[...,1];pl=step(x,torch.stack((a,kl),-1));ph=step(x,torch.stack((a,kh),-1))
    span=wrap(ph[...,2]-pl[...,2]);frac=(wrap(y[...,2]-pl[...,2])/span.clamp_min(1e-8)).clamp(0,1);kk=torch.where(span>1e-7,kl+frac*(kh-kl),k)
    return torch.stack((a,kk),-1)

def fit_offline(x,y,mask,iters=30):
    # Feasible endpoint sequence by differentiable bounded integration. Local fit,
    # not a globally optimal control estimate; target velocities may be noisy.
    z=torch.zeros((*y.shape[:-1],2),device=x.device,requires_grad=True);opt=torch.optim.Adam([z],lr=.15)
    def forward():
        q=x;states=[]
        for j in range(y.shape[1]):q=step(q,decode(q,z[:,j]));states.append(q)
        return torch.stack(states,1)
    for _ in range(iters):
        opt.zero_grad();q=forward();err=(q[...,:2]-y[...,:2]).square().sum(-1)+.1*(q[...,3]-y[...,3]).square()+.5*wrap(q[...,2]-y[...,2]).square();loss=(err*mask).sum()/mask.sum().clamp_min(1)+.001*z.square().mean();loss.backward();opt.step()
    with torch.no_grad():return forward()


def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--workers',type=int,default=2);p.add_argument('--max-batches',type=int,default=0);p.add_argument('--window',type=int,default=5);p.add_argument('--fit-steps',type=int,default=0);p.add_argument('--fit-iters',type=int,default=30);p.add_argument('--fit-batches',type=int,default=10);a=p.parse_args();assert 4<=a.window<=11 and 0<=a.fit_steps<=20 and a.fit_iters>0;dev=setup(17,a.device);out={}
 for split in ('train','val','test_id','test_ood'):
  try:dl=loader(a.data,split,a.batch_size,a.workers)
  except ValueError:continue
  vals=collections.defaultdict(list)
  def add(key,v,m):
   if m.any():vals[key].append(v[m].detach().cpu().numpy())
  for j,b in enumerate(dl):
   if a.max_batches and j>=a.max_batches:break
   b=move(b,dev);x=b['x'][:,10];y=b['x'][:,11];valid=b['valid'][:,10]&b['valid'][:,11];non=valid.clone();non[:,0]=False
   for name,q in [('raw',x),('velocity',causal_state(b['x'][:,11-a.window:11],b['valid'][:,11-a.window:11],'velocity')),('pose',causal_state(b['x'][:,11-a.window:11],b['valid'][:,11-a.window:11],'pose'))]:
    _,u,clip,km=inverse_target(q,y);pred=step(q,u)
    for label,m in [('ego',valid&~non),('moving',non&(x[...,3]>=1)),('slow',non&(x[...,3]<1))]:
     k=name+'/'+label+'/';add(k+'accel_projection',clip[...,0],m);add(k+'curvature_projection',clip[...,1],m&km);add(k+'position_error',(pred[...,:2]-y[...,:2]).norm(dim=-1),m);add(k+'velocity_error',(pred[...,3]-y[...,3]).abs(),m);add(k+'heading_error',wrap(pred[...,2]-y[...,2]).abs(),m);add(k+'initial_speed_change',(q[...,3]-x[...,3]).abs(),m);add(k+'lateral_acc',pred[...,3].square()*pred[...,5].abs(),m)
   with torch.no_grad():
    u=inverse_measurement_target(x,y);pred=step(x,u)
    for label,m in [('ego',valid&~non),('moving',non&(x[...,3]>=1)),('slow',non&(x[...,3]<1))]:
     k='discrete_inverse/'+label+'/';add(k+'position_error',(pred[...,:2]-y[...,:2]).norm(dim=-1),m);add(k+'velocity_error',(pred[...,3]-y[...,3]).abs(),m);add(k+'heading_error',wrap(pred[...,2]-y[...,2]).abs(),m)
   if a.fit_steps and j<a.fit_batches:
    yy=b['x'][:,11:11+a.fit_steps];mask=b['valid'][:,10:11+a.fit_steps].long().cumprod(1)[:,1:].bool()&non[:,None];q=fit_offline(x,yy,mask,a.fit_iters)
    add('offline_fit/position_error',(q[...,:2]-yy[...,:2]).norm(dim=-1),mask);add('offline_fit/velocity_error',(q[...,3]-yy[...,3]).abs(),mask);add('offline_fit/heading_error',wrap(q[...,2]-yy[...,2]).abs(),mask)
    # Same subset baseline: integrate logged one-step endpoint proxies without reset.
    r=x;pred=[]
    for t in range(a.fit_steps):
     _,u,_,_=inverse_target(b['x'][:,10+t],yy[:,t]);r=step(r,u);pred.append(r)
    r=torch.stack(pred,1);add('offline_baseline/position_error',(r[...,:2]-yy[...,:2]).norm(dim=-1),mask);add('offline_baseline/velocity_error',(r[...,3]-yy[...,3]).abs(),mask);add('offline_baseline/heading_error',wrap(r[...,2]-yy[...,2]).abs(),mask)
  out[split]={k:dict(n=len(z),mean=float(z.mean()),p50=float(np.quantile(z,.5)),p95=float(np.quantile(z,.95)),p99=float(np.quantile(z,.99))) for k,v in vals.items() for z in [np.concatenate(v)]}
 dump(a.out,dict(config=vars(a),manifest_sha256=manifest_hash(a.data),splits=out,warning='History-only estimator comparison against raw observations; offline fit uses future only for diagnostic, never online or action residualization.'))
if __name__=='__main__':main()
