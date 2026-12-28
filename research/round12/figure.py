from pathlib import Path
import sys, numpy as np,pandas as pd
from matplotlib import font_manager as fm
import matplotlib.pyplot as p
font=sys.argv[2] if len(sys.argv)>2 else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(font)
ink='#152D45';sea='#007F78';warm='#BF532E';blue='#335FBD'
p.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':12,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
R=Path(sys.argv[1])/'round21';D=R/'matched/jobs/main';P=R/'replication/pooled'
def read(f):return pd.read_csv(f)
t=read(P/'paired.csv');q=read(R/'replication/factor_summary.csv')
fig,ax=p.subplots(2,2,figsize=(15.8,10))
fig.subplots_adjust(left=.125,right=.965,top=.822,bottom=.135,hspace=.62,wspace=.34)
fig.text(.047,.93,'TaskFlow-WM    /    V21    从任务特征到执行效果',fontsize=23,weight='bold')
fig.text(.048,.88,'A、B、C 的差值为前项减后项，负值表示改善。误差线为场景配对 95% 区间。D 为同一批原始日志的候选检索。',fontsize=13)
for i,a in enumerate(ax.flat):
    a.spines[:].set_visible(False)
    a.grid(axis='x' if i in (0,2) else 'y',color='#DFE8F2')
    a.set_axisbelow(True);a.tick_params(length=0,pad=6)
    a.set_title(['A    2 秒末端绝对误差差值（mm）','B    全体 Energy 差值（mm）','C    早期竞争单车干预 ADE 差值（mm）','D    横穿场景命中数（共 68 场）'][i],loc='left',fontsize=15,pad=16,weight='bold')
def dot(a,x,i,c):
 a.plot([1000*x.lo,1000*x.hi],[i,i],color=c,lw=2);a.scatter(1000*x.delta,i,s=42,color=c,zorder=4)
a=ax[0,0];a.axvline(0,color=ink,lw=1)
for j,(met,c,n) in enumerate([('lateral_abs20',blue,'横向'),('longitudinal_abs20',sea,'纵向')]):
 for k,arm in enumerate(['base-off direct-off','refresh-maint base-off','prior-maint base-off']):
  dot(a,t.query('contrast==@arm and group=="all" and metric==@met').iloc[0],2-k+.12-j*.24,c)
 a.scatter([],[],color=c,label=n)
a.legend(frameon=False,ncol=2,loc='lower left');a.set_ylim(-.8,2.45);a.set_yticks(range(3),['Prior-Maint − Base','Refresh-Maint − Base','Base − Direct'],fontsize=10)
a=ax[0,1];a.axhline(0,color=ink,lw=1)
for j,(arm,c,n) in enumerate([('base-off direct-off',blue,'Base − Direct'),('prior-maint base-off',warm,'Prior-Maint − Base')]):
 x=np.fromstring(t.query('contrast==@arm and group=="all" and metric=="energy"').per_seed.iloc[0],sep=' ')*1000
 a.bar(np.arange(3)-.17+.34*j,x,width=.32,color=c,label=n)
 for k,v in enumerate(x):a.text(k-.17+.34*j,v+(1 if v>0 else -3.5),f'{v:+.1f}',ha='center',color=c,fontsize=11)
a.set_xticks(range(3),['种子 17','种子 29','种子 43']);a.set_ylim(-25,26);a.legend(frameon=False,loc='upper left',fontsize=11)
a=ax[1,0];a.axvline(0,color=ink,lw=1)
for j,(arm,c,n) in enumerate([('prior-maint_best',blue,'Prior-Maint'),('rule-maint_best',sea,'Rule-Maint')]):
 for k,ct in enumerate(['null-pin','true-null','true-wrong','true-online']):
  dot(a,q.query('arm==@arm and group=="early" and contrast==@ct and metric=="ade"').iloc[0],3-k+.11-j*.22,c)
 a.scatter([],[],color=c,label=n)
a.set_yticks(range(4),['双校正 − 在线','正确 − 错误','正确 − 置空','置空 − 保持']);a.legend(frameon=False,ncol=2,loc='lower left');a.set_ylim(-.92,3.4)
a=ax[1,1]
x=read(R/'geometry/physical21.csv').query('group=="cross"').set_index('method').loc[['map','heading','time']]
for j,(m,c,n) in enumerate([('match',blue,'位置命中'),('footprint',sea,'车身覆盖'),('within2',warm,'覆盖且相差 ≤2 s')]):
 h=np.round(x[m]*x.scenes)
 a.bar(np.arange(3)+.25*(j-1),h,width=.23,color=c,label=n)
 for k,v in enumerate(h):a.text(k+.25*(j-1),v+.75,str(int(v)),ha='center',color=c)
a.legend(frameon=False,ncol=3,fontsize=10,loc='upper center');a.set_ylim(0,44);a.set_xticks(range(3),['仅地图','增加航向','再加时间硬筛'])
fig.text(.048,.044,'A、B 使用 459 场验证数据。C 覆盖 66 辆车、27 场，三个种子共享场景。干预使用日志代理对象。D 的时间差基于实际车身占用。',fontsize=12,color='#456079')
p.savefig('R21-evidence.png',dpi=155)
