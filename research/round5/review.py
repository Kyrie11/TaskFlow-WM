"""Read server V14 archives only. No training or synthetic generation."""
import sys,json,zipfile,io,hashlib
from pathlib import Path
import numpy as np,pandas as pd
D=Path(sys.argv[1]);O=Path(sys.argv[2]);O.mkdir(exist_ok=True,parents=True)
rng=np.random.default_rng(73)
keys=['test_id','test_ood','reactive_toy','matched/shape_contrast']
seeds=[17,29,43]
F={};finger={};times=[];unit=[];plans=[];checks=[];sids={};total=0;hist=[]
for fn in sorted(D.glob('*14*results.zip')):
 z=zipfile.ZipFile(fn);read=lambda p:json.loads(z.read(p));frozen=fn.name.startswith('frozen')
 if not frozen:
  c=read('launch_config.json')
  assert read('launch_status.json')['status']=='complete'
  assert c['manifest_sha256']==hashlib.sha256(z.read('data_manifest.json')).hexdigest()
  cfg={k:v for k,v in c.items() if k not in ['stage','base','seeds','modes']}
  plans.append(cfg);assert all(i==plans[0] for i in plans)
  jobs=read('parallel_status.json')['jobs'];assert len(jobs)==len(c['modes'])*len(c['seeds']) and all(j['status']=='complete' for j in jobs)
  total+=len(jobs)
  a=min(j['start_s'] for j in jobs);b=max(j['start_s']+j['elapsed_s'] for j in jobs)
  times.append(dict(file=fn.name,jobs=len(jobs),start=a,end=b,elapsed=b-a,jobs_per_hour=len(jobs)*3600/(b-a)))
 roots=sorted(k[:-len('/reactive_toy/scenes.csv')] for k in z.namelist() if k.endswith('/reactive_toy/scenes.csv'))
 if not frozen:assert len(roots)==len(jobs)
 for root in roots:
  seed,mode=root.split('/');seed=int(seed[5:]);assert seed in seeds
  sh=hashlib.sha256()
  for f in sorted(k for k in z.namelist() if k.startswith(root+'/') and k.endswith('/scenes.csv')):
   sh.update(z.read(f))
  key=(mode,seed)
  unit.append(dict(archive=fn.name,mode=mode,seed=seed,duplicate=key in finger,hash=sh.hexdigest()))
  if key in finger:
   assert finger[key]==sh.hexdigest(),key
   continue
  finger[key]=sh.hexdigest()
  if not frozen:
   h=[json.loads(t) for t in z.read(root+'/train/history.jsonl').splitlines()]
   assert len(h)==12
   hist.append(dict(mode=mode,seed=seed,best=min(h,key=lambda v:v['val_motion'])['epoch'],train_val=sum(i['seconds'] for i in h),val=min(i['val_motion'] for i in h)))
  for sp in keys[2:] if frozen else keys:
   p=root+'/'+sp
   t=read(p+'/metrics.json');conf=t['config']
   assert (conf['seed'],conf['samples'],conf['horizon'])==(17,4,20)
   if 'manifest_sha256' in t:assert t['manifest_sha256']==plans[0]['manifest_sha256']
   df=pd.read_csv(io.BytesIO(z.read(p+'/scenes.csv')),dtype={'sid':str},float_precision='round_trip').set_index('sid').sort_index().drop(columns=['layout','near_ego'])
   assert df.index.is_unique
   assert df.index.equals(sids.setdefault(sp,df.index))
   def by(x):return x.groupby(x.index.str.split(':').str[0]).mean()
   y=by(df)
   for k,x in y.mean().dropna().items():
    u=t['groups']['all'][k];checks.append(abs(x-u['mean']))
   F[mode,seed,sp]=y
   if sp==keys[2]:
    F[mode,seed,'brake']=by(df[df.index.str.endswith(':-2')]);F[mode,seed,'accel']=by(df[df.index.str.endswith(':+2')])
   if sp in keys[:2] and mode=='v13_velocity_init' and seed==17:print('Ego',sp,y.ego_replay_ade_m.describe(percentiles=[.95,.99]))
print(total,len(hist),len(finger),len(checks),max(checks));assert max(checks)<1e-8
pd.DataFrame(unit).to_csv(O/'job_map.csv',index=False);pd.DataFrame(times).to_csv(O/'timings.csv',index=False);pd.DataFrame(hist).to_csv(O/'train.csv',index=False)
audit=dict(config=plans[0],runs=total,unique_runs=len(hist),frozen=len(finger)-len(hist),checks=len(checks),max_error=max(checks))
(O/'audit.json').write_text(json.dumps(audit,indent=2))
stats=pd.DataFrame([dict(split=t,mode=m,seed=s,**df.mean()) for (m,s,t),df in F.items()])
stats.to_csv(O/'seed.csv',index=False)
stats.groupby(['split','mode']).mean().drop(columns='seed').to_csv(O/'means.csv')
modes=sorted(set(k[0] for k in F))
V='v13_velocity_init';P='v2d_persistent'
pairs=[(i,V) for i in modes if i.startswith(('v1','v2')) and i!=V]
for base,comparisons in [('v11_resource','v14_va v14_k v13_velocity_init'),('v14_local','v14_broadcast v14_front v14_permuted'),('v14_surface_off','v14_linear v14_shared v14_context v14_quadratic v14_front_linear'),('v14_context','v14_linear v14_quadratic v14_front_linear v14_front_lag3 v14_front_avg v14_front_mix'),('v14_linear','v14_quadratic v14_front_linear v14_shared'),('v14_front_linear','v14_front_lag3 v14_front_avg v14_front_mix v14_front'),('v14_front_avg','v14_front_mix'),('v2d_refresh','v2d_geometry v2d_nominal v2d_speed v2d_persistent'),('v2d_speed','v2d_persistent'),('v2d_geometry','v2d_persistent'),('mechanism_no_exp','mechanism_native mechanism_broadcast mechanism_local mechanism_reverse mechanism_front mechanism_permuted'),('mechanism_local','mechanism_front mechanism_permuted mechanism_reverse'),('free_binding_refresh','free_binding_native free_binding_anchor free_binding_bind'),('free_binding_anchor','free_binding_native'),('free_binding_bind','free_binding_native')]:
 pairs.extend((t,base) for t in comparisons.split())
pairs.extend((m,'zero') for m in modes)
focus='ade_m energy_m near_velocity_mae_2s actor_frame_lat_mae_m actor_frame_long_mae_m jerk_abs_mean slow_jerk moving_jerk moving_jerk_gt8 slow_jerk_gt8 slow_ade_m moving_ade_m matched_collision_tick_fraction substep_lateral_acc_gt5_fraction response_path_velocity_mae response_path_affected_mae response_path_false_abs response_onset_mae_s response_missed_onset_fraction first_path_mae second_path_mae parallel_abs leader_abs affected_signed_bias_2s response_shape_velocity_mae first_follower_shape_mae parallel_shape_false_abs'.split()
zeros=dict(response_path_velocity_mae='response_path_zero_mae',response_path_affected_mae='affected_path_zero',first_follower_shape_mae='first_follower_zero_mae',response_shape_velocity_mae='truth_response_shape_velocity_abs')
rows=[]
for split in [*keys,'brake','accel']:
 for col in focus:
  vals={m:np.stack([F[m,s,split][col].values for s in seeds],1) for m in modes if (m,17,split) in F and col in F[m,17,split]}
  if not vals:continue
  if col in zeros:
   vals['zero']=np.stack([F[V,s,split][zeros[col]].values for s in seeds],1)
  groups={}
  for m,b in dict.fromkeys(pairs):
   if m not in vals or b not in vals:continue
   mask=np.isfinite(vals[m]+vals[b]).all(1)
   if mask.any():groups.setdefault(mask.tobytes(),[]).append((m,b))
  for k,ps in groups.items():
   mask=np.frombuffer(k,bool);n=int(mask.sum())
   X=np.stack([vals[m][mask] for m,b in ps],2);Y=np.stack([vals[b][mask] for m,b in ps],2)
   delta=X-Y;dd=delta.mean(0)
   joint=np.concatenate([delta.reshape(n,-1),Y.mean(1)],1)
   a=[];h=[];r=[]
   for _ in range(30):
    w=rng.multinomial(n,np.full(n,1/n),size=100)/n
    u=w@joint;t=u[:,:3*len(ps)].reshape(100,3,-1)
    a.append(t.mean(1));h.append((t*rng.multinomial(3,[1/3]*3,size=100)[:,:,None]).sum(1)/3)
    r.append(a[-1]/np.maximum(1e-12,u[:,3*len(ps):]))
   ci=np.quantile(np.vstack(a),[.025,.975],axis=0);c2=np.quantile(np.vstack(h),[.025,.975],axis=0);rr=np.quantile(np.vstack(r),.975,axis=0)
   for j,(m,b) in enumerate(ps):
    rows.append(dict(split=split,metric=col,model=m,baseline=b,n=n,x=X[:,:,j].mean(),y=Y[:,:,j].mean(),delta=dd[:,j].mean(),lo=ci[0,j],hi=ci[1,j],crosslo=c2[0,j],crosshi=c2[1,j],relhi=rr[j],d17=dd[0,j],d29=dd[1,j],d43=dd[2,j]))
pd.DataFrame(rows).to_csv(O/'paired.csv',index=False)
# Use model-predicted switches for descriptive diagnosis only, never as logged truth.
rows=[]
for sp in keys[:2]:
 for s in seeds:
  d=F['v2d_refresh',s,sp]
  for c in ('binding_change_fraction','front_binding_change_fraction'):
   for tag,mask in [('all',d[c].notna()),('yes',d[c]>0),('no',d[c]==0)]:
    for metric in ['ade_m','near_velocity_mae_2s']:
     x=F[P,s,sp][metric]-d[metric]
     rows.append(dict(split=sp,seed=s,kind=c,status=tag,n=x[mask].count(),metric=metric,delta=x[mask].mean()))
pd.DataFrame(rows).to_csv(O/'desc_switch.csv',index=False)
