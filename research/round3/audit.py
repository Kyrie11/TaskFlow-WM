from pathlib import Path
import numpy as np, pandas as pd, json, sys
dd=Path(sys.argv[1] if len(sys.argv)>1 else 'res')
out=Path(sys.argv[2] if len(sys.argv)>2 else 'work/out');out.mkdir(exist_ok=True,parents=True)
v='v12_v11';o='v12_objective';m='v12_measurement';c='v12_oldcrop';e='v12_exposure';b='v2b_binding'
names={}; frames={};records=[];hist=[];pairs=[];refs={};detail=[]
def rd(p):return json.loads(p.read_text())
def frame(path):
 x=pd.read_csv(path,dtype={'sid':str});assert x.sid.is_unique
 x=x.set_index('sid').drop(columns=['layout','near_ego'])
 return x
def add(k,s,x):
 assert x.index.is_unique
 x=x.groupby(x.index.str.split(':').str[0],sort=True).mean()
 if s in refs:assert x.index.equals(refs[s]),(s,k)
 else: refs[s]=x.index
 frames[k,s]=x
 records.append(dict(stage=k[0],model=k[1],split=s,n=len(x),**x.mean().to_dict()))
 return x
for st in [o,m,c,v,e,b]:
 root=dd/st;cfg=rd(root/'launch_config.json');names[st]=cfg['modes']
 assert rd(root/'launch_status.json')['status']=='complete'
 for mo in names[st]:
  k=(st,mo);d=root/'seed_17'/mo
  info=rd(d/'train/config.json');assert info['manifest_sha256']==cfg['manifest_sha256'] and info['objective']==cfg['objective']
  h=pd.read_json(d/'train/history.jsonl',lines=True);assert len(h)==cfg['epochs']
  best=h.loc[h.val_motion.idxmin()]
  hist.append(dict(stage=st,model=mo,epoch=best.epoch,val_motion=best.val_motion,seconds=h.seconds.sum(),proxy_fraction=best.train.get('reliable_proxy_fraction'),code=cfg['code_sha256'],manifest=cfg['manifest_sha256']))
  for s in ['test_id','test_ood','reactive_toy']+(['reactive_profiles','reactive_profiles/shape_contrast'] if st==e else []):
   x=frame(d/s/'scenes.csv')
   if s.startswith('reactive'):
    for label,z in x.groupby(x.index.str.split(':').str[-1]):
     detail.append(dict(stage=st,model=mo,split=s,profile=label,n=len(z),**z.mean().to_dict()))
    if 'shape' in s:
     for t in ['speed','position']:x['abs_'+t]=abs(x['ego_endpoint_'+t+'_difference'])
     x['shape_minus_zero']=x.response_shape_velocity_mae-x.truth_response_shape_velocity_abs
    else:
     x['path_minus_zero']=x.response_path_velocity_mae-x.response_path_zero_mae
     x['follow_minus_zero']=x.R_follower_velocity_mae_2s-x.zero_R_follower_velocity_mae_2s
   add(k,s,x)
for z in [hist,records,detail]:pd.DataFrame(z).to_csv(out/('history.csv' if z is hist else 'means.csv' if z is records else 'profiles.csv'),index=False)
diags=[]
for path in sorted((dd/b).glob('diagnostic_*')):
 x=frame(path/'scenes.csv');r=dict(diagnostic=path.name,n=len(x),**x.mean().to_dict())
 for which in ['accel','curvature']:
  w=x['logged_reliable_'+which+'_count'];r['weighted_'+which]=(w*x['logged_'+which+'_within_task_fraction']).sum()/w.sum();r['count_'+which]=w.sum()
 for key,sign in [('gap_anchor_delta_v',-1),('lateral_anchor_delta_pos',1),('speed_anchor_delta_v',1)]:
  z=sign*x[key].dropna();r[key+'_n']=len(z);r[key+'_correct']=(z>0).mean();r[key+'_above01']=(z>.1).mean();r[key+'_median']=z.median()*sign
 diags.append(r)
pd.DataFrame(diags).to_csv(out/'diagnostics.csv',index=False)
def contrast(k,kk,s):
 x,y=frames[k,s].align(frames[kk,s],join='inner');assert len(x)==len(refs[s])
 diff=x-y
 metrics= [u for u in diff if u not in ['valid_agent_ticks','logged_collision_tick_fraction']]
 return diff[metrics],y[metrics]
def record(d,ref,l,s):
 rng=np.random.default_rng(2137)
 for n,cols in [(n,[i for i in d if d[i].count()==n]) for n in set(d.count()) if n]:
  for mask in sorted(set(d[i].notna().to_numpy().tobytes() for i in cols)):
   sel=[i for i in cols if d[i].notna().to_numpy().tobytes()==mask];X=d[sel].dropna().to_numpy()
   means=X.mean(0); base=ref[sel].where(d[sel].notna()).mean().values;prob=np.abs(X).max(0)>0
   lo=means.copy();hi=means.copy()
   if prob.any():
    data=X[:,prob];boot=[]
    for j in range(0,3000,100):
     ab=rng.integers(n,size=(100,n));w=np.stack([np.bincount(a,minlength=n) for a in ab]);boot.append(w@data/n)
    lo[prob],hi[prob]=np.percentile(np.vstack(boot),[2.5,97.5],axis=0)
   for i,name in enumerate(sel):
    pairs.append(dict(contrast=l,split=s,metric=name,n=n,baseline=base[i],delta=means[i],lo=lo[i],hi=hi[i],pct=100*means[i]/base[i] if abs(base[i])>1e-10 else np.nan))
def compare(a,b_,label):
 for s in refs:
  if (a,s) in frames and (b_,s) in frames:record(*contrast(a,b_,s),label,s)
for mo in names[m]:compare((m,mo),(o,mo),'measurement-robust.'+mo)
for mo in names[c]:compare((v,mo),(c,mo),'new-old.'+mo)
for st,idx in [(v,[(a,i) for i in [0,1,2,3] for a in range(i+1,7)]+[(5,4),(6,5)]),(e,[(a,i) for i in range(6) for a in range(i+1,7)]),(b,[(a,i) for i in range(6) for a in range(i+1,7)])]:
 for a,i in idx:
  k=names[st][a];kk=names[st][i];compare((st,k),(st,kk),st+'.'+k+'-'+kk)
for st in [e,b]:
 for mo in set(names[st])&set(names[v]):compare((st,mo),(v,mo),st+'-v11.'+mo)
for s in ['test_id','test_ood','reactive_toy']:
 for i,j,k,l,label in [(2,1,4,3,'bounds_x_persist'),(2,5,6,1,'identity_x_anchor')]:
  q=lambda t:frames[(b,names[b][t]),s]
  record((q(i)-q(j))-(q(k)-q(l)),q(l),label,s)
for (k,s),x in frames.items():
 if 'minus_zero' in ' '.join(x.columns):
  d=x[[u for u in x if 'minus_zero' in u]];record(d,d*0,'.'.join(k)+'-zero',s)
pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
print(len(records),len(pairs),'ok')
