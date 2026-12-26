"""python research/round8/audit.py <extracted R17 directory>."""
from pathlib import Path
import json,sys,hashlib,re
import numpy as np,pandas as pd
o=Path(__file__).resolve().parent/'out';o.mkdir(exist_ok=True)
root=Path(sys.argv[1])/'round17';D=root/'matched/jobs/screen'
def read(p):return json.loads(p.read_text())
s=pd.read_csv(D/'summary.csv')
p=pd.read_csv(D/'paired.csv')
m=s.set_index(['arm','group'])
assert m.index.is_unique and s.seed.unique().tolist()==[17] and s.split.unique().tolist()==['val']
z=pd.read_csv(D/'cluster.csv.gz',dtype={'key':str})
assert not z.duplicated(['split','group','contrast','key','metric']).any()
M=m.to_dict('index')
assert all(x=='val' for x in p.split)
err=[abs(sum(u*M[k,r.group][r.metric] for k,u in zip(r.contrast.split(),[1,-1,-1,1]))-r.delta) for r in p.itertuples()]
assert np.isfinite(err).all() and max(err)<1.e-10
a=z.groupby(['contrast','group','metric']).delta.agg(['mean','size','median'])
t=a.join(p.set_index(['contrast','group','metric']))
assert (t['size']==t.n).all()
diff=(t['mean']-t.delta).abs().max()
assert diff<1.e-10
t.to_csv(o/'scene_checks.csv')
cfg=read(D/'plan.json');timing=[]
h=hashlib.sha256()
for mod in ('taskflow','tf17'):
    for f in sorted((o.parents[2]/mod).glob('*.py')):h.update(f.read_bytes())
assert h.hexdigest()==cfg['code_sha']
for k,options in cfg['jobs'].items():
    r=D/k;c=read(r/'config.json')
    assert all(c[n]==cfg[n] for n in ('data_sha','code_sha','index_hash'))
    assert all(c[n]==v for n,v in options.items())
    j=pd.read_json(r/'train.jsonl',lines=True);done=read(r/'done.json')
    time=read(D/(k+'.timing.json'))
    assert time['rc']==0 and len(j)==12
    timing.append(dict(arm=k,**time,best=done['epoch'],train_val=j.seconds.sum(),load=j.loader_wait_s.sum(),val=j.val_s.sum(),peak=j.peak_mb.max(),score=sum(done['score_seconds'].values())))
df=pd.DataFrame(timing);df.to_csv(o/'timing.csv',index=False)
rows=[]
for g in ['moving_change','mobile_confirmed','all','moving_front']:
    for c in ('mark-off base-off','mark-off near-off','mark-off mark-off@clock-off','mark-off mark-off@teacher-off','mark-off@teacher-off mark-off@clock-off','base-long base-off','base-mem base-mem@base-long'):
        v=z[(z.group==g)&(z.contrast==c)].pivot(index='key',columns='metric',values='delta')*1000
        if v.empty:continue
        y=v.ade
        rng=np.random.default_rng(1818)
        boot=y.values[rng.integers(len(y),size=(5000,len(y)))].mean(1)
        rows.append(dict(group=g,pair=c,n=len(y),mean=y.mean(),median=y.median(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
            improved=int((y<0).sum()),lat_worse=int((v.lateral_abs20>0).sum()),drop_max_abs=y.drop(y.abs().idxmax()).mean(),
            r_lon=y.corr(v.longitudinal_abs20),r_lat=y.corr(v.lateral_abs20)))
pd.DataFrame(rows).to_csv(o/'sensitivity.csv',index=False)
L=read(root/'matched/latent.json')
lat=[dict(split=k,arm=m,group=g,**r) for k,d in L['metrics'].items() for m,v in d.items() for g,r in v.items()]
pd.DataFrame(lat).to_csv(o/'latent.csv',index=False)
bench=read(root/'wide/bench.json')
pd.DataFrame([{k:v for k,v in f.items() if k!='seconds'}|{'arm':a} for a,f in bench['modes'].items()]).to_csv(o/'bench.csv',index=False)
graphlog=(root/'graph.log.tail').read_text()
q=re.findall(r"'pairs': (\d+), 'raw': (\d+), 'unexpected_dt': (\d+).*?\) (\d+)",graphlog)
stats=dict(rows=len(p),maxerr=max(err),cluster_rows=len(z),reconstructed=len(t),scene_err=diff,models=len(df),last_epoch=int((df.best==12).sum()),loader_frac=df.load.sum()/df.train_val.sum(),last_graph=q[-1] if q else None)
print(stats)
(o/'audit.json').write_text(json.dumps(stats,indent=2))
selected=p[p.group.isin('all moving_change mobile_confirmed risk19 moving_front group_replacement group_reacquired front other_near confirmed'.split())&p.metric.isin('ade energy speed mark_hit lateral_abs20 longitudinal_abs20 reset_brier19 onset_ibs joint19'.split())]
selected.to_csv(o/'selected.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
navy='#13334b';teal='#008773';red='#bc482d';gray='#60788e';blue='#356bc1'
plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axes=plt.subplots(2,2,figsize=(15,10))
fig.subplots_adjust(left=.085,right=.974,top=.838,bottom=.11,wspace=.29,hspace=.47)
fig.text(.045,.939,'TaskFlow-WM    /    换绑预测的误差主要出现在哪里？',size=21,weight='bold')
fig.text(.045,.893,'R17    ·    15 个模型    ·    matched 验证集    ·    seed 17    ·    2 秒滚动预测    ·    场景等权',color=gray,size=12)
for ax,title in zip(axes.flat,['A    移动换绑组的横向绝对误差（m）','B    Mark 相对 Base 的逐场景差值（mm）','C    移动确认组的 ADE（mm），同一 Mark 权重','D    移动跟驰组的速度变化发生率（%）']):
    ax.set_title(title,loc='left',size=13,weight='bold',pad=13,color=navy)
    ax.grid(axis='y',color='#e3ebf0');ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
ax=axes[0,0]
for name,c,label in [('mark-off',red,'Mark'),('mark-off@teacher-off',navy,'Mark + 时刻与对象'),('near-off',blue,'Near'),('base-off',teal,'Base')]:
    ax.plot([.5,1,1.5,2],[M[name,'moving_change']['lateral_abs'+str(x)] for x in [5,10,15,20]],'o--' if name.startswith('mark-off@') else 'o-',color=c,label=label,lw=2,ms=4)
ax.legend(frameon=False);ax.set_xticks([.5,1,1.5,2]);ax.set_xlabel('滚动时间（s）')
ax=axes[0,1];v=z[(z.group=='moving_change')&(z.contrast=='mark-off base-off')].pivot(index='key',columns='metric',values='delta')*1000
ax.scatter(v.lateral_abs20,v.ade,s=40,c=np.where(v.ade>0,red,teal),alpha=.8)
ax.axhline(0,color=gray,lw=.8);ax.axvline(0,color=gray,lw=.8)
ax.text(.06,.87,'39 场  ·  相关系数 0.891',transform=ax.transAxes)
ax.set(xlabel='末端横向绝对误差差值',ylabel='ADE 差值')
ax=axes[1,0]
for i,(name,label,color) in enumerate([('mark-off','在线预测',red),('mark-off@clock-off','给定时刻',teal),('mark-off@teacher-off','给定时刻与对象',blue)]):
    a=M[name,'mobile_confirmed']['ade']*1000
    ax.scatter(a,i,color=color,s=82);ax.text(a+.16,i,f'{a:.2f}',va='center')
ax.set_yticks(range(3),['在线预测','给定时刻','给定时刻与对象']);ax.set_xlim(783,791.5);ax.set_ylim(2.5,-.5);ax.grid(axis='x',color='#e3ebf0');ax.set_xlabel('局部刻度，越小越好')
ax=axes[1,1];names=['base-off','base-mem','base-long','base-long@base-off','base-delay']
b=ax.bar(range(5),[M[k,'moving_front']['onset_pred']*100 for k in names],color=[navy,blue,teal,gray,teal],width=.58)
ax.bar_label(b,fmt='%.2f',padding=3);ax.set_ylim(0,103);ax.set_xticks(range(5),['Off','Mem','Long','Long 关分支','Delay'])
ax.axhline(75.481,color=red,ls='--');ax.text(.01,.05,'观测代理 75.48%',color=red,transform=ax.transAxes,bbox=dict(fc='white',ec='none'))
fig.text(.045,.034,'A、B 为同车道移动换绑（56 辆 / 39 场）。C 为首次确认换绑且起点在移动（75 辆 / 48 场）。D 为移动跟驰（208 辆 / 208 场），速度变化不代表因果响应。',size=10,color=gray)
fig.savefig(o/'R17-evidence.png',dpi=155)
