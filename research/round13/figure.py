from pathlib import Path
import numpy as np,pandas as pd,sys,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
if Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').exists():
    mpl.rcParams['font.family']=fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
mpl.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':'#19334a','xtick.color':'#496279','ytick.color':'#19334a'})
root=Path(sys.argv[1]);out=Path(__file__).parent
s=pd.read_csv(out/'sensitivity.csv');p=pd.read_csv(root/'matched/jobs/main/paired.csv')
def a(n,g='all',m='ade'):
    z=s[(s.effect==n)&(s.group==g)&(s.metric==m)].iloc[0];return z[['mean','lo','hi']].to_numpy(float)
def b(n,g,m='ade'):
    z=p[(p.contrast==n)&(p.group==g)&(p.metric==m)].iloc[0];return z[['delta','lo','hi']].to_numpy(float)*1000
fig,ax=plt.subplots(2,2,figsize=(14,8.7))
fig.patch.set_facecolor('#f6f8fb')
def panel(ax,title,labels,values):
    ax.set_facecolor('#f6f8fb');ax.set_title(title,loc='left',fontweight='bold',fontsize=14,pad=14)
    ax.spines[:].set_visible(False);ax.grid(axis='x',color='#d9e2ea',linewidth=.65)
    ax.axvline(0,color='#728598',linewidth=1.1)
    for j,(m,l,h) in enumerate(values):
        c='#08796e' if h<0 else '#bc4d29' if l>0 else '#5d7287'
        ax.errorbar(m,j,xerr=[[m-l],[h-m]],fmt='o',markersize=7,capsize=4,lw=2.1,color=c)
        ax.text(1.02,j,f'{m:+.2f}',color=c,transform=ax.get_yaxis_transform(),ha='left',va='center',fontweight='bold')
    ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.5,-.5);ax.tick_params(length=0,pad=6)
    ax.margins(x=.075)
panel(ax[0,0],'A   任务输入相对几何复制组  ·  ADE',['Base 全通道','Yaw 方向误差','Core 误差与越界','NoYaw 去方向及名义控制'],[a(x+' - copy') for x in ['off','yaw','core','noyaw']])
panel(ax[0,1],'B   同一对照  ·  Energy 原尺度',['Base 全通道','Yaw 方向误差','Core 误差与越界','NoYaw 去方向及名义控制'],[a(x+' - copy',m='energy') for x in ['off','yaw','core','noyaw']])
panel(ax[1,0],'C   正确身份的额外作用  ·  ADE',['Prior 交互（27 场）','Rule 交互（27 场）','早期正确 − 空（31 场）','自然转空 − 保持（148 场）'],[a('prior interaction null','legacy'),a('rule interaction null','legacy'),a('true - null','new10'),a('null - pin','open')])
panel(ax[1,1],'D   同权重执行校正相对 Dual  ·  ADE',['只接新车（56 场）','只接新车（早期 31 场）','只转空（148 场）','只接新车（全体 459 场）'],[b('dual-maint@dual-'+x+' dual-maint',g) for x,g in [('newonly','exit_new'),('newonly','new10'),('openonly','exit_open'),('newonly','all')]])
fig.subplots_adjust(left=.155,right=.934,bottom=.126,top=.825,wspace=.74,hspace=.55)
fig.text(.032,.933,'TaskFlow-WM    /    V22     几何强对照与换绑执行',fontsize=21,fontweight='bold')
fig.text(.033,.884,'差值单位为毫米，负值较好。横线为场景配对 95% 区间，三种子先平均。右侧数字为平均差值。',fontsize=12)
fig.text(.033,.034,'A–C  使用场景明细重算，D  使用原始配对表。交互 = (正确 − 空) Maint − (正确 − 空) Off。区间未包含训练种子总体方差。',fontsize=11)
fig.savefig(out/'R22-evidence.png',dpi=170)
