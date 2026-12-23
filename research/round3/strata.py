import pandas as pd,numpy as np,sys
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else 'res')
out=Path(sys.argv[2] if len(sys.argv)>2 else 'work/out')
def load(m,s,st='v12_exposure'):
 return pd.read_csv(p/st/'seed_17'/m/s/'scenes.csv',index_col='sid')
rows=[]
def summarize(name,x,y):
 x,y=x.align(y);d=(x-y).dropna();rng=np.random.default_rng(17);n=len(d)
 l,h=np.quantile(np.hstack([d.values[rng.integers(n,size=(100,n))].mean(1) for _ in range(30)]),[.025,.975])
 rows.append([name,n,x.mean(),y.mean(),d.mean(),l,h])
a,b=[load(m,'reactive_profiles') for m in ['v11_exposure','v11_resource']]
for group,df in a.groupby(a.index.str.split(':').str[-1]):
 for k in ['response_path_velocity_mae','response_path_false_abs','response_path_affected_mae','response_missed_onset_fraction']:
  summarize('E-R '+group+' '+k,df[k],b.loc[df.index,k])
for s in ['test_id','test_ood']:
 a,b=[load('v11_resource',s,st) for st in ['v12_v11','v12_oldcrop']]
 assert set(a.index)==set(b.index)
 assert np.allclose(a.cv_ade_m,b.loc[a.index].cv_ade_m)
 change=a.logged_lane_dist_gt4_fraction-b.logged_lane_dist_gt4_fraction
 for g,mask in [('gt4_down5pp',change<-.05),('other',change>=-.05),('ego_over20cm',a.ego_replay_ade_m>.2),('ego_atmost20cm',a.ego_replay_ade_m<=.2)]:
  idx=mask[mask].index
  summarize('crop_new-old '+s+' '+g,a.loc[idx,'ade_m'],b.loc[idx,'ade_m'])
  summarize('E-R '+s+' '+g,load('v11_exposure',s).loc[idx,'ade_m'],a.loc[idx,'ade_m'])
for s in ['test_id','test_ood']:
 d=[load(m,s,'v2b_binding') for m in ['v2b_feature_persistent','v2b_feature_refresh','v2a_persistent','v2a_refresh']]
 for i in [0,2]:
  for name,m in [('whole',d[i+1].binding_change_fraction==0),('changed',d[i+1].binding_change_fraction>0)]:
   summarize('post_hoc '+s+' '+str(i)+' '+name,d[i].loc[m,'ade_m'],d[i+1].loc[m,'ade_m'])
q=pd.DataFrame(rows,columns=['contrast','n','candidate','baseline','delta','lo','hi']);q.to_csv(out/'strata.csv',index=False);print(q[~q.contrast.str.contains('false|affected|missed|post_hoc')].round(5).to_string(index=False))
