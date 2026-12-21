"""Cross-fitted pre-action nuisance residual covariance, not a causal estimator.
Each scene contributes once per context cell; no future outcome in context.
"""
import argparse,collections
import numpy as np
import torch
from .common import setup,loader,move,dump,manifest_hash
from .data import stable_hash
from .features_v11 import context
from .physics import inverse_target


def basis(a,degree):
    if degree==1:return a
    return np.concatenate((a,a*a,a[:,:1]*a[:,1:2]),1) if a.shape[1]==2 else np.concatenate((a,a*a),1)

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--workers',type=int,default=2);p.add_argument('--folds',type=int,default=5);p.add_argument('--ridge',type=float,default=10);p.add_argument('--degree',type=int,choices=[1,2],default=1);p.add_argument('--longitudinal-only',action='store_true');p.add_argument('--reliable-only',action='store_true');p.add_argument('--max-batches',type=int,default=0);a=p.parse_args();assert a.folds>=2 and a.ridge>0;dev=setup(17,a.device);cells=collections.defaultdict(list);counts=collections.Counter()
 with torch.no_grad():
  for j,b in enumerate(loader(a.data,'train',a.batch_size,a.workers)):
   if a.max_batches and j>=a.max_batches:break
   b=move(b,dev);x=b['x'][:,10];v=b['valid'][:,10];e=x[:,0];_,u,clip,km=inverse_target(e,b['x'][:,11,0]);action=(u-e[:,4:6])/x.new_tensor([1.,.025]);good=v[:,0]&b['valid'][:,11,0]
   if not a.longitudinal_only:good=good&km
   if a.reliable_only:good=good&(clip[:,0]<.25)&(torch.ones_like(km) if a.longitudinal_only else clip[:,1]<.005)
   if a.longitudinal_only:action=action[:,:1]
   f,m,_=context(x,v,b,'v11_exposure',return_meta=True);dist=(x[...,:2]-e[:,None,:2]).norm(dim=-1);cell=m['lane_ok'].long()*4+m['zone_mask'].long()*2+(dist<25).long();mask=v.clone();mask[:,0]=False
   # Pre-action own state and history, averaged resource context within cell.
   hist=b['x'][:,:11,0,3:6];hm=b['valid'][:,:11,0];histmean=(hist*hm[...,None]).sum(1)/hm.sum(1,keepdim=True).clamp_min(1)/x.new_tensor([30.,5.,.22]);ego=torch.cat((e[:,3:6]/x.new_tensor([30.,5.,.22]),histmean),1)
   for i,sid in enumerate(b['sid']):
    counts['seen']+=1
    if not good[i]:continue
    counts['eligible']+=1
    for c in cell[i,mask[i]].unique().tolist():
     q=mask[i]&(cell[i]==c);z=torch.cat((ego[i],f[i,q].mean(0))).cpu().numpy();cells[c].append((stable_hash(sid)%a.folds,z,action[i].cpu().numpy()))
 results={}
 for c,rows in cells.items():
  fold=np.array([r[0] for r in rows]);X=np.stack([r[1] for r in rows]);A=np.stack([r[2] for r in rows]);Y=basis(A,a.degree);res=np.full_like(Y,np.nan,dtype=float)
  for k in range(a.folds):
   tr=fold!=k;te=~tr
   if tr.sum()<10 or not te.any():continue
   mu=X[tr].mean(0);sd=X[tr].std(0).clip(.01);xx=np.column_stack((np.ones(len(X)),(X-mu)/sd));reg=np.eye(xx.shape[1])*a.ridge;reg[0,0]=0
   w=np.linalg.solve(xx[tr].T@xx[tr]+reg,xx[tr].T@Y[tr]);res[te]=Y[te]-xx[te]@w
  ok=np.isfinite(res).all(1)
  if ok.sum()<2:results[str(c)]={'n':len(rows),'oof_n':int(ok.sum()),'status':'insufficient'};continue
  cov=lambda q:np.atleast_2d(np.cov(q.T));raw=cov(Y[ok]);Q=cov(res[ok]);eig,vec=np.linalg.eigh(Q)
  results[str(c)]=dict(n=len(rows),oof_n=int(ok.sum()),fold_counts=np.bincount(fold,minlength=a.folds).tolist(),raw_covariance=raw.tolist(),residual_covariance=Q.tolist(),raw_eigenvalues=np.linalg.eigvalsh(raw).tolist(),eigenvalues=eig.tolist(),eigenvectors=vec.tolist(),rank_thresholds={str(t):int((eig>t).sum()) for t in [.001,.005,.01,.02]},residual_variance_ratio=float(np.trace(Q)/max(np.trace(raw),1e-12)))
 dump(a.out,dict(config=vars(a),manifest_sha256=manifest_hash(a.data),counts=dict(counts),cells=results,warning='Cross-fitted action-basis residual covariance with coarse cells; rank is scale/threshold dependent, not proof of overlap or causal identification. No response outcome fitted.'))
if __name__=='__main__':main()
