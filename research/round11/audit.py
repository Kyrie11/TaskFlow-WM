"""Run from the V21 project with one argument, the extracted upload root."""
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
proj=Path(__file__).resolve().parents[2];sys.path.insert(0,str(proj))
from tf21.aggregate import summarize
root=Path(sys.argv[1]);r=root/'round20';m=r/'matched/jobs/main';o=Path(__file__).parent/'out';o.mkdir(exist_ok=True)
h=hashlib.sha256()
for k in ('taskflow','tf20'):
 for f in sorted((proj/k).glob('*.py')):h.update(f.read_bytes())
assert h.hexdigest()==json.loads((root/'bundle.json').read_text())['code']
for f in r.glob('*/jobs/*/*/config.json'):assert json.loads(f.read_text())['code_sha']==h.hexdigest()
import tempfile,shutil
for g in ['old','focus_main']:
 with tempfile.TemporaryDirectory() as tmp:
  d=Path(tmp)
  for f in (r/g).glob('*20.csv'):shutil.copy(f,d)
  summarize(d);shutil.copy(d/'factor_summary.csv',o/(g+'.csv'))
u=pd.read_csv(m/'cluster.csv.gz',dtype={'key':str})
s=pd.read_csv(m/'summary.csv')
rows=[]
def score(tag,group,metric,v):
 assert v.index.is_unique and np.isfinite(v).all()
 x=v.values*1000;n=len(x);rng=np.random.default_rng(2101)
 if n<2:return
 lo,hi=np.quantile(np.concatenate([x[rng.integers(n,size=(100,n))].mean(1) for k in range(50)]),[.025,.975])
 rows.append([tag,group,metric,n,x.mean(),lo,hi,np.median(x),int((x<0).sum()),(x.sum()-x.min())/(n-1),(x.sum()-x.max())/(n-1)])
for (gr,metric),a in u[u.metric.isin(['ade','energy','energy75','energy50'])].groupby(['group','metric']):
 t=a.pivot(index='key',columns='contrast',values='delta')
 for label,b,c in [('bound-maint','prior-bound prior-impact','prior-impact prior-maint'),('bound-speed','prior-bound prior-impact','prior-impact prior-speed'),('refreshMaint-base','refresh-maint refresh-off','refresh-off base-off'),('maint-direct','prior-maint base-off','base-off direct-off'),('bound-base','prior-bound prior-impact','prior-impact base-off')]:
  if b in t and c in t:score(label,gr,metric,t[b]+t[c])
 for label,b,c in [('gold-pin','gold-maint base-off','prior-maint base-off'),('prior-vs-gold','prior-maint base-off','gold-maint base-off')]:
  if b in t and c in t and label!='gold-pin':score(label,gr,metric,t[b]-t[c])
 if metric!='ade' or gr not in ('contest_mobile','contest_early'):continue
 df=pd.read_csv(r/'focus_main/focal20.csv',keep_default_na=False,na_values=['','nan'],dtype={'key':str})
 df=df[df.mobile==1] if gr=='contest_mobile' else df[df.tick<=10]
 w={}
 for (arm,ck),f in df.groupby(['arm','checkpoint']):
  p=f.pivot(index=['key','slot'],columns='path',values='ade').groupby('key').mean()
  assert t.index.equals(p.index)
  w[arm+ck]=p
  if ck=='best':
   ref=s[(s.group==gr)&(s.arm==arm)].ade.item()
   assert abs(ref-p.online.mean())<1e-5,(ref,p.online.mean())
   for k in ('true','clock','null','online','pin','early'):
    score(arm+' '+k+'-base',gr,metric,t[arm+' base-off']+p[k]-p.online)
 pm=w['prior-maintbest'];po=w['prior-offbest']
 score('maint-prior:identity interaction',gr,metric,pm.true-pm.wrong-po.true+po.wrong)
 score('maint-prior:online-use',gr,metric,pm.online-pm.pin-po.online+po.pin)
 score('last-best',gr,metric,w['prior-maintlast'].online-pm.online)
df=pd.DataFrame(rows,columns='contrast group metric scenes delta lo hi median wins omit_best omit_worst'.split())
df.to_csv(o/'derived_mm.csv',index=False)
print(df.query('group in ["contest_early","contest_mobile"] and metric=="ade" and (contrast.str.contains("prior-maint|interaction|last-best|online-use"))').round(3).to_string(index=False))
print(df.query('group in ["all","moving_front"] and contrast in ["bound-maint","refreshMaint-base","bound-base"]').pivot(index=['group','contrast'],columns='metric',values='delta').round(3))
