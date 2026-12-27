"""python research/round11/plot.py EXTRACTED_R20_ROOT [CJK_FONT]"""
from pathlib import Path
import sys, numpy as np,pandas as pd
from matplotlib import font_manager as fm
import matplotlib.pyplot as p
font=sys.argv[2] if len(sys.argv)>2 else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(font)
ink='#152D45';sea='#007F78';warm='#BF532E';blue='#335FBD'
p.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':12,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
o=Path(__file__).parent/'out'
old,focus,extra=[pd.read_csv(o/(t+'.csv')) for t in ['old','focus_main','derived_mm']]
d=Path(sys.argv[1])/'round20/matched/jobs/main'
pa=pd.read_csv(d/'paired.csv')
fig,ax=p.subplots(2,2,figsize=(15,9.6))
fig.subplots_adjust(left=.104,right=.963,top=.826,bottom=.119,hspace=.58,wspace=.32)
fig.text(.055,.93,'TaskFlow-WM   /   V20 实验复核',fontsize=24,weight='bold')
fig.text(.056,.88,'差值均为前项减后项，负值表示误差降低。误差线为场景配对 Bootstrap 95% 区间，未校正多重比较。',fontsize=13)
for i,a in enumerate(ax.flat):
    a.spines[:].set_visible(False)
    a.grid(axis='y' if i in [0,3] else 'x',color='#DFE8F2')
    a.set_axisbelow(True);a.tick_params(length=0,pad=7)
    a.set_title(['A    移动换绑  /  横向绝对误差差值（mm）','B    早期竞争  /  单车干预 ADE 差值（mm）','C    全体与关键子组  /  ADE 差值（mm）','D    移动跟驰  /  Energy 差值（mm）'][i],loc='left',fontsize=15,pad=16,weight='bold')
a=ax[0,0]
for k,t,c in [('total','Cut − Mark',blue),('curvature','曲率贡献',sea),('acceleration','加速度贡献',warm)]:
    m=old.query('group=="moving_change" and contrast==@k').set_index('metric').loc[['lat5','lat10','lat15','lat20']]*1
    a.plot([.5,1,1.5,2],1000*m.delta,'o-' if k!='curvature' else 's--',color=c,label=t,lw=2.6)
a.set_xticks([.5,1,1.5,2],['0.5 s','1 s','1.5 s','2 s']);a.set_ylim(-900,140);a.legend(frameon=False,loc='lower left',fontsize=11)
def dot(a,x,i,c):
    a.plot([x.lo,x.hi],[i,i],color=c,lw=2);a.scatter(x.delta,i,s=42,color=c,zorder=4)
a=ax[0,1];a.axvline(0,color=ink,lw=1)
keys=['null-pin','true-null','true-wrong','true-online']
for j,(df,arm,color,name) in enumerate([(old,'cut-off_best',blue,'Cut  三种子'),(focus,'prior-maint_best',sea,'Prior-Maint  单种子')]):
    q=df.query('arm==@arm and group=="early" and metric=="ade"').set_index('contrast')
    for i,k in enumerate(keys):dot(a,q.loc[k,['lo','hi','delta']]*1000,3-i+.105-j*.21,color)
    a.scatter([],[],s=32,color=color,label=name)
a.set_yticks(range(4),['双校正 − 在线','正确 − 错误','正确 − 置空','置空 − 保持']);a.set_ylim(-.95,3.42);a.legend(loc='lower left',frameon=False,fontsize=10,ncol=2)
a=ax[1,0];a.axvline(0,color=ink,lw=1)
for j,(g,k) in enumerate([('all','base-off direct-off'),('all','prior-maint base-off'),('moving_front','prior-maint base-off'),('moving_change','prior-maint base-off')]):
    row=pa.query('metric=="ade" and group==@g and contrast==@k').iloc[0]
    dot(a,row[['lo','hi','delta']]*1000,3-j,sea if j!=3 else warm)
    a.text(1000*row.hi+1,3-j,'%+.2f'%(1000*row.delta),va='center',fontsize=11)
a.set_xlim(-14,37);a.set_ylim(-.45,3.45);a.set_yticks(range(4),['移动换绑','移动跟驰','全体','全体 B−D']);a.set_xlabel('下三行均为 Prior-Maint − Base',fontsize=11)
a=ax[1,1];a.axhline(0,color=ink,lw=1)
for j,(lab,name,c) in enumerate([('refreshMaint-base','Refresh-Maint − Base',blue),('bound-maint','Bound − Maint',sea),('prior-impact prior-maint','Impact − Maint',warm)]):
    tab=extra if j<2 else pa
    q=tab.query('group=="moving_front" and contrast==@lab').set_index('metric').loc[['energy','energy75','energy50']]
    a.plot([0,1,2],q.delta*(1000 if j==2 else 1),'o-',lw=2.5,color=c,label=name)
a.set_xticks([0,1,2],['1.00 ×','0.75 ×','0.50 ×']);a.set_ylim(-17,8);a.legend(loc='lower right',ncol=2,fontsize=10,frameon=False)
fig.text(.055,.031,'A 用 V19 权重做 V20 分轴回放（39 场）。B 为 27 场。C 中 B−D 表示 Base − Direct。C、D 仅种子 17。所有结果均为验证集诊断。',fontsize=11,color='#456079')
p.savefig('R20-evidence.png',dpi=155)
