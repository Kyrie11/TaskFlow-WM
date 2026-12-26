"""python research/round10/audit.py <unpacked R19>/round19 [out]"""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
D=Path(sys.argv[1])/'matched/jobs'
O=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent/'out'
O.mkdir(exist_ok=True,parents=True)
h=hashlib.sha256()
for key in ('taskflow','tf19'):
 for f in sorted((Path(__file__).resolve().parents[2]/key).glob('*.py')):h.update(f.read_bytes())
assert {json.loads(f.read_text())['code_sha'] for f in D.glob('*/*/config.json')}=={h.hexdigest()}
print(h.hexdigest())
def read(q):
 p=D/q/'cluster.csv'
 return pd.read_csv(p if p.exists() else p.with_suffix('.csv.gz'),dtype=dict(key=str))
d=read('pooled')
c=d[d.metric.isin(['ade','energy','lateral_abs20'])].pivot(index=['group','metric','key'],columns='contrast',values='delta')*1000
A=c['cut-off base-off'];B=c['cut-off cut-off@clock-off'];C=c['cut-off cut-off@teacher-off']
tab={'Cut-Mark':c['cut-off mark-off'],'Clock-Cut':-B,'Teacher-Clock':B-C,'Teacher-Base':A-C,'Clock-Base':A-B,'IDgain-TimeGain':C-2*B,'Cut-Base':A}
assert np.allclose((B-C).dropna(),c['cut-off@teacher-off cut-off@clock-off'].dropna())
out=[]
for name,t in tab.items():
 for (g,m),q in t.dropna().groupby(level=[0,1]):
  v=np.sort(q.values);n=len(q)
  if n<2:continue
  rng=np.random.default_rng(20)
  lo,hi=np.quantile(np.hstack([v[rng.integers(n,size=(100,n))].mean(1) for _ in range(50)]),[.025,.975])
  out.append([name,g,m,n,v.mean(),lo,hi,np.median(v),sum(v<0),v[1:].mean(),v[:-1].mean(),v[:3].sum(),v.sum()])
o=pd.DataFrame(out,columns='contrast group metric scenes mm lo hi median better drop_min drop_max sum_low3 sum'.split())
o.to_csv(O/'contrasts.csv',index=False)
print(o.query("group=='contest_early' and metric!='lateral_abs20'").round(3).to_string(index=False))
gr=[]
for f in D.glob('*/*/gradient.jsonl'):
 for r in map(json.loads,f.read_text().splitlines()):
  for name in ('curvature','long'):
   z=r[name]
   gr.append((f.parent.name.split('_')[0],f.parent.name.split('_')[1],r['epoch'],name,z['ce'],z['motion'],.1*z['ce']/z['motion'],z['cosine']))
pd.DataFrame(gr,columns='model seed epoch channel ce main weighted_ratio cosine'.split()).to_csv(O/'grad.csv',index=False)
p=pd.read_csv(D/'pooled/paired.csv')
cal=pd.read_csv(D/'screen/calibration.csv')
from matplotlib import pyplot as plt,font_manager as fm
font=fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':11})
fig,axes=plt.subplots(2,2,figsize=(13,8.3),layout='constrained')
blue='#135b83';red='#b94d2a';green='#06816c'
ax=axes[0,0]
for k,color,lab in [('lateral_abs',blue,'横向'),('longitudinal_abs',red,'纵向')]:
 v=p.query("group=='moving_change' and contrast=='cut-off mark-off'").set_index('metric')
 ax.plot([.5,1,1.5,2],[v.loc[k+str(j),'delta']*1000 for j in (5,10,15,20)],'o-',lw=2,color=color,label=lab)
ax.set(xticks=[.5,1,1.5,2],xlabel='预测时长（秒）',ylabel='绝对位置误差差值（mm）');ax.legend();ax.set_title('A   Cut 减 Mark   ·   稳定车道换绑，39 场')
ax=axes[0,1]
for j,(k,color) in enumerate(zip(['Clock-Cut','Teacher-Clock','Teacher-Base'],[blue,green,red])):
 q=o.query("group=='contest_early' and metric=='ade' and contrast==@k").iloc[0]
 ax.plot([q.lo,q.hi],[j,j],color=color,lw=3);ax.scatter(q.mm,j,color=color,s=70);ax.text(q.mm,j+.09,'%+.2f'%q.mm,ha='center',color=color)
ax.set(yticks=[0,1,2],yticklabels=['校正时钟','再校正对象','两者校正后对 Base'],ylim=(-.3,2.42),xlabel='ADE 差（mm），场景自助法 95% 区间');ax.axvline(0,color='#8095a0',ls='--');ax.set_title('B   同一 Cut 权重的干预   ·   早期竞争，27 场')
ax=axes[1,0]
for label,color in [('base-long_17',blue),('split-link_17',green)]:
 t=cal.query("group=='all'").pivot(index='scale',columns='model',values='energy')
 v=((t[label]-t['base-off_17'])*1000).loc[['original','fixed75','crossfit']]
 ax.plot([1,.75,.5],v,'o-',color=color,label=label,lw=2)
ax.set(xticks=[1,.75,.5],xlim=(1.03,.47),xlabel='两轴共同噪声倍率',ylabel='相对 Base 的 Energy 差（mm）');ax.axhline(0,color='#8095a0',ls='--');ax.legend();ax.set_title('C   同权重改尺度后排序反转   ·   种子 17，459 场')
ax=axes[1,1]
z=pd.read_csv(D.parents[1]/'sweep10000/zones.csv')
for j,(key,col) in enumerate(zip(['n3d65','n6d140','fallback'],[blue,'#8da3af',green])):
 d=z[z.arm==key].set_index('group').loc[['all','t10','near']]
 a=ax.bar(np.arange(3)+(j-1)*.24,100*d.hit8/d.pairs,.225,color=col,label=['原搜索','扩大搜索','加航向'][j])
 ax.bar_label(a,fmt='%.1f')
ax.set(xticks=range(3),xticklabels=['全部 957','锚点 10 共 546','近同时 52'],ylabel='正例 Top-8 命中率（%）',ylim=(0,78));ax.legend(ncol=3,loc='upper right');ax.set_title('D   冲突几何检索   ·   重叠窗口按场景聚类')
for ax in axes.flat:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('TaskFlow-WM    /    R19    ·    A、B 为三种子场景均值，负值表示误差降低',fontsize=16,color='#17384d')
fig.savefig(O/'R19-evidence.png',dpi=155)
