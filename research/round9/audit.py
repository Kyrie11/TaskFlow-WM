"""python research/round9/audit.py <unpacked R18 bundle>"""
from pathlib import Path
import sys,hashlib,json,numpy as np,pandas as pd
o=Path(__file__).resolve().parent/'out';o.mkdir(exist_ok=True)
root=Path(sys.argv[1])/'round18';D=root/'matched/jobs/screen'
def read(f):return json.loads(f.read_text())
cfg=read(D/'plan.json')
h=hashlib.sha256()
for dr in ('taskflow','tf18'):
 for f in sorted((o.parents[2]/dr).glob('*.py')):h.update(f.read_bytes())
assert h.hexdigest()==cfg['code_sha']==read(root.parent/'bundle.json')['code']
time=[]
for k,v in cfg['jobs'].items():
 c=read(D/k/'config.json')
 assert all(c[t]==u for t,u in v.items()) and all(c[t]==cfg[t] for t in ('index_hash','data_sha','code_sha'))
 r=read(D/(k+'.timing.json'));b=read(D/k/'done.json');j=pd.read_json(D/k/'train.jsonl',lines=True)
 assert r['rc']==0 and len(j)==12 and np.isclose(b['val'],j.val_motion.min())
 time.append(dict(job=k,best=b['epoch'],seconds=r['elapsed'],peak=j.peak_mb.max(),loader=j.loader_wait_s.sum(),whole=j.seconds.sum(),validation=j.val_s.sum()))
tm=pd.DataFrame(time);tm.to_csv(o/'timing.csv',index=False)
s=pd.read_csv(D/'summary.csv');p=pd.read_csv(D/'paired.csv')
assert s.seed.unique().tolist()==[17] and s.split.unique().tolist()==['val']
m=s.set_index(['arm','group']);assert m.index.is_unique
M=m.to_dict('index')
err=max(abs(M[a,r.group][r.metric]-M[b,r.group][r.metric]-r.delta) for r in p.itertuples() for a,b in [r.contrast.split()])
z=pd.read_csv(D/'cluster.csv.gz',dtype={'key':str,'metric':'category','group':'category','contrast':'category'})
ix=['contrast','group','metric']
assert not z.duplicated(ix+['key']).any()
a=z.groupby(ix,observed=True).delta.agg(['mean','size','median']).join(p.set_index(ix))
diff=(a['mean']-a.delta).abs().max()
assert (a['size']==a.n).all() and diff<1e-10 and err<1e-10
a.to_csv(o/'checks.csv')
meta=dict(n=len(time),last=int((tm.best==12).sum()),rows=len(p),max_error=err,scene_rows=len(z),pairs=len(a),scene_max_error=diff,wait_ratio=tm.loader.sum()/tm.whole.sum())
print(meta);(o/'audit.json').write_text(json.dumps(meta,indent=2))
sub=z[z.metric.isin(['ade','energy','lateral_abs20'])].copy()
confirmed=set(sub[(sub.group=='confirmed')&(sub.contrast=='gold-off pin-off')].key)
assert len(confirmed)==58
out=[]
for g,d in sub.groupby('group',observed=True):
 if g not in ('moving_change','all','contest','mobile_confirmed','early_event','late_event','moving_front','risk19'):continue
 groups=[(g,d)]
 if g=='all':groups+=[('scene_event',d[d.key.isin(confirmed)]),('scene_no_scored_event',d[~d.key.isin(confirmed)])]
 for group,f in groups:
  for (pair,metric),x in f.groupby(['contrast','metric'],observed=True):
   v=x.delta.values*1000
   if pair.split()[0] not in ('cut-off','gold-off','base-long','base-off','history-idmem','contextual-off','memorygoal-off'):continue
   if not len(v):continue
   rng=np.random.default_rng(19)
   b=np.concatenate([v[rng.integers(len(v),size=(100,len(v)))].mean(1) for _ in range(20)])
   l,u=np.quantile(b,[.025,.975])
   out.append(dict(group=group,pair=pair,metric=metric,n=len(v),mean=v.mean(),lo=l,hi=u,median=np.median(v),improved=int((v<0).sum()),drop_max=np.delete(v,np.argmax(np.abs(v))).mean()))
pd.DataFrame(out).to_csv(o/'robust.csv',index=False)
L=read(root/'matched/latent.json')['metrics']['val']
pd.DataFrame([dict(arm=k,group=g,**v) for k,row in L.items() for g,v in row.items()]).to_csv(o/'latent.csv',index=False)
p[p.group.isin('moving_change mobile_confirmed stable_risk all contest early_event late_event moving_front front_disagree risk19'.split())&p.metric.isin('ade energy speed onset_ibs lateral_abs20 time_joint19 time_ibs19 mark_hit'.split())].to_csv(o/'key.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
navy='#15334b';teal='#008679';red='#b7472a';blue='#3668ad';muted='#627990'
plt.rcParams.update({'font.size':11,'axes.unicode_minus':False,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axs=plt.subplots(2,2,figsize=(15,10));fig.subplots_adjust(left=.09,right=.965,bottom=.11,top=.84,hspace=.52,wspace=.34)
fig.text(.045,.94,'TaskFlow-WM   /   隔离分类梯度后，运动预测恢复了多少？',size=21,weight='bold')
fig.text(.045,.894,'R18    ·    matched 验证集    ·    seed 17    ·    26 个训练模型    ·    A、B、D 采用场景等权，C 按观测加权',color=muted,size=12)
for ax,title in zip(axs.flat,['A   移动换绑组的横向绝对误差（m）','B   Gold 的 ADE 差值（mm），负值更好','C   换绑后保留状态的作用（相对硬重置的 MAE 差，m/s）','D   移动跟驰组的速度变化发生率（%）']):
 ax.set_title(title,loc='left',size=13,weight='bold',pad=14);ax.grid(axis='y',color='#e0e9ee');ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
ax=axs[0,0]
for arm,color in [('Mark',red),('NoCE',muted),('Cut',teal),('Base',navy)]:
 ax.plot([.5,1,1.5,2],[M[arm.lower()+'-off','moving_change']['lateral_abs'+str(k)] for k in [5,10,15,20]],'o--' if arm in ('Base','NoCE') else 'o-',lw=2,color=color,label=arm)
ax.legend(frameon=False);ax.set_xticks([.5,1,1.5,2]);ax.set_xlabel('滚动时间（s）')
ax=axs[0,1];ax.axvline(0,color=navy,lw=1)
for i,(g,ref) in enumerate([('mobile_confirmed','base'),('mobile_confirmed','refresh'),('mobile_confirmed','pin'),('contest','foil'),('mobile_confirmed','timed'),('mobile_confirmed','early')]):
 for j,co in enumerate([blue,teal]):
  if j and i<2:continue
  row=a.loc[('gold-off '+('gold-off@' if j else '')+ref+'-off',g,'ade')]
  ax.plot([row.lo*1000,row.hi*1000],[5-i-j*.22]*2,color=co,lw=1.6)
  ax.plot(row.delta*1000,5-i-j*.22,'o',color=co,label=('独立训练' if not j else '同一权重') if i==2 else None)
ax.set_yticks(range(6),['Early','Timed','Foil *','Pin','Refresh','Base']);ax.legend(frameon=False,loc='lower right',fontsize=10);ax.set_xlabel('场景配对 95% 区间，* 仅有替代对象的组')
ax=axs[1,0];ax.axhline(0,color=navy,lw=1)
for g,tag,col in [('switch','换绑当拍',teal),('after1_3','第 1–3 拍',blue),('after4_10','第 4–10 拍',red)]:
 ax.plot([0,.25,.5,.75,1],[L[k][g]['mae']-L['hard'][g]['mae'] for k in ('hard','soft25','soft50','soft75','carry')],'o-',label=tag,color=col,lw=2)
ax.set_xticks([0,.25,.5,.75,1]);ax.set_xlabel('换绑时的相对记忆保留比例');ax.legend(frameon=False,fontsize=10)
ax=axs[1,1]
for i,(name,col) in enumerate([('off',navy),('long',teal)]):
 v=M['base-'+name,'moving_front'];vs=[v['detected_meanpath'],v['onset_pred'],M['base-'+name+'@base-'+name+'75','moving_front']['onset_pred']]
 b=ax.bar(np.arange(3)+(i-.5)*.32,np.array(vs)*100,width=.30,color=col,label=name.capitalize())
 ax.bar_label(b,fmt='%.2f',padding=3)
ax.set_ylim(0,103);ax.set_xticks(range(3),['无噪声路径','原尺度采样','0.75 倍尺度采样']);ax.axhline(v['onset_rate']*100,color=red,ls='--',lw=1.6,label='观测 75.48%');ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.28))
fig.text(.045,.025,'A 为 39 场，B 为移动确认 48 场或有替代对象 49 场。C 的三个时段不是固定队列。D 为 208 场，速度阈值事件不能替代因果响应。',color=muted)
fig.savefig(o/'R18-evidence.png',dpi=160)
