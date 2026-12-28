"""Pass extracted R21 root. All outputs derived from measurements or existing trained arms."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json,hashlib
here=Path(__file__).resolve().parent;dest=here/'out';base=here.parents[1]
R=Path(sys.argv[1])/'round21';D=R/'matched/jobs/main';P=R/'replication/pooled';W=R.parent/'round20/wide/jobs/roles'
def digest(v):
 h=hashlib.sha256()
 for d in ['taskflow','tf20']+(['tf21'] if v else []):
  for f in sorted((base/d).glob('*.py')):h.update(f.read_bytes())
 return h.hexdigest()
sha=[digest(False),digest(True)]
for queue in [D,P,R/'replication/matched/jobs/rep',W]:
 meta=json.loads((queue/'status.json').read_text());assert not meta['partial']
 cfg=list(queue.glob('*/config.json'))
 if queue!=P:assert len(cfg)==meta['complete']
 for f in cfg:assert json.loads(f.read_text())['code_sha']==sha[int(queue==D)]
def load(d):return pd.read_csv(d,dtype={'key':str})
rows=[]
def stat(name,group,metric,x):
 a=np.asarray(x)*1000; assert np.isfinite(a).all()
 n=len(a);rng=np.random.default_rng(22)
 lo,hi=np.quantile(np.concatenate([a[rng.integers(0,n,(100,n))].mean(1) for _ in range(50)]),[.025,.975])
 rows.append([name,group,metric,n,a.mean(),lo,hi,np.median(a),int(sum(a<0)),(a.sum()-min(a))/(n-1)])
t=load(D/'cluster.csv.gz')
for (g,m),f in t[t.group.isin(['all','moving_front','moving_change'])&t.metric.isin(['ade','energy','energy50','energy75'])].groupby(['group','metric']):
 x=f.pivot(index='key',columns='contrast',values='delta')
 stat('nom_interaction',g,m,x['base-off base-rest']-x['base-nom direct-off'])
 for effect,b,c in [('nom_mean','base-off base-rest','base-nom direct-off'),('rest_mean','base-off base-nom','base-rest direct-off')]:
  stat(effect,g,m,.5*(x[b]+x[c]))
for path,name,metric,gr,arm in [(D/'risk_17/risk_scene.csv','base_vs_direct','gap_mae','all','base-off'),(D/'risk_17/risk_scene.csv','base_vs_direct','cost_mae','all','base-off')]:
 x=load(path);a=x[x.group==gr].pivot(index='key',columns='arm',values=metric)
 stat(name,gr,metric,a[arm]-a['direct-off'])
a=load(R/'frozen/frozen_scene.csv')
for g in ('all','moving_front'):
 for met in ['ade','speed']:
  z=a[a.group==g].pivot(index='key',columns=['arm','trial'],values=met)
  for name in ['speed','impact','bound']:
   stat('frozen_'+name+'_vs_off',g,met,z[name,name]-z[name,'maint'])
s=load(P/'summary.csv');p=load(P/'paired.csv');focus=load(R/'replication/factor_summary.csv')
assert (s.groupby(['arm','group']).seed.nunique()==3).all()
for cmp in ['base-off direct-off','prior-maint base-off','refresh-maint base-off','rule-maint base-off','prior-maint refresh-maint']:
 a,b=cmp.split()
 for metric in ['ade','energy','energy50']:
  vals=s[(s.group=='all')&s.arm.isin([a,b])].pivot(index='seed',columns='arm',values=metric)
  v=p.query('group=="all" and metric==@metric and contrast==@cmp').iloc[0]
  np.testing.assert_allclose(vals[a]-vals[b],np.fromstring(v.per_seed,sep=' '),atol=1e-7)
u=[]
for a in ['prior-maint','rule-maint','prior-off','rule-off']:
 q=focus[(focus.group=='early')&(focus.metric=='ade')&(focus.arm==a+'_best')].set_index('contrast')
 assert (q.scenes==27).all() and (q.rows==198).all()
 np.testing.assert_allclose(q.loc['true-null','delta']+q.loc['null-pin','delta'],q.loc['true-pin','delta'])
 online=s[(s.group=='contest_early')&s.arm.isin([a,'base-off','refresh-maint'])].pivot(index='seed',columns='arm',values='ade')
 for ref in ['base-off','refresh-maint']:
  for k in ['online','clock','true']:
   e=online[a]-online[ref]
   if k!='online':e=e+np.fromstring(q.loc[k+'-online','per_seed'],sep=' ')
   u.append([a,ref,k,*list(1000*e),1000*e.mean()])
pd.DataFrame(u,columns='arm ref path s17 s29 s43 average_mm'.split()).to_csv(dest/'focal_gap.csv',index=False)
df=pd.DataFrame(rows,columns='contrast group metric scenes mean lo hi median better omit_best'.split())
df.to_csv(dest/'derived_x1000.csv',index=False)
print(df.query('group=="all" and metric in ["ade","energy","gap_mae","cost_mae"] or group=="moving_front" and metric=="ade"').round(4).to_string(index=False))
print(pd.read_csv(dest/'focal_gap.csv').head(12).round(2).to_string(index=False))
print('checked',sha)
