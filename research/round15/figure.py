from pathlib import Path
import pandas as pd,sys,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():mpl.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
mpl.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':'#19334a','xtick.color':'#496279','ytick.color':'#19334a'})
out=Path(__file__).parent
old=pd.read_csv(Path(sys.argv[1])/'round24/report/paired.csv.gz')
new=pd.read_csv(out/'extra.csv')
def get(g,k):
    df=new if k in ('open_main','time_main','event:noEvent bridge') else old
    v=df[(df.group==g)&(df.contrast==k)&(df.metric=='ade')]
    assert len(v)==1
    return v.iloc[0][['mean','lo','hi']].to_numpy(float)*1000
fig,axes=plt.subplots(2,2,figsize=(15.2,9.2))
fig.patch.set_facecolor('#f5f8fa')
def panel(ax,title,data):
    ax.set_facecolor('#f5f8fa');ax.set_title(title,loc='left',fontweight='bold',fontsize=14,pad=15)
    ax.spines[:].set_visible(False);ax.grid(axis='x',color='#d7e1ea',linewidth=.75)
    ax.axvline(0,color='#728598',linewidth=1.2)
    for j,(label,g,k) in enumerate(data):
        m,l,h=get(g,k);c='#05786d' if h<0 else '#ba4928' if l>0 else '#59718a'
        ax.errorbar(m,j,xerr=[[m-l],[h-m]],fmt='o',markersize=7,capsize=4,lw=2.1,color=c)
        ax.text(1.03,j,f'{m:+.2f}',color=c,transform=ax.get_yaxis_transform(),ha='left',va='center',fontweight='bold')
    ax.set_yticks(range(len(data)),[x[0] for x in data]);ax.set_ylim(len(data)-.5,-.5);ax.tick_params(length=0,pad=6)
panel(axes[0,0],'01   全体  ·  459 场',[
('原始几何，保持 − 重定心','all','raw reactive'),('显式约束，保持 − 重定心','all','goal instant'),('保持时，约束 − 原始几何','all','goal raw'),('持续目标与约束的交互','all','goal instant raw reactive')])
panel(axes[0,1],'02   约束执行  ·  非空换绑 56 场',[
('显式约束 − 原始几何','exit_new','goal raw'),('当前引用 − 可行替代','exit_new','goal goal:alternate'),('保留制动尾项 − 删除','exit_new','bridge bridge:noMemory'),('Bridge − 强基线','exit_new','bridge adapter')])
panel(axes[1,0],'03   梯度与后验  ·  459 场',[
('空对象梯度主效应','all','open_main'),('时刻梯度主效应','all','time_main'),('后验训练后关闭 − Bridge','all','event:noEvent bridge'),('同权重，开启 − 关闭后验','all','event event:noEvent')])
panel(axes[1,1],'04   响应  ·  移动跟驰 208 场',[
('整个分支开启 − 关闭','moving_front','expo24 expo24:noResponse'),('连续影响 − 仅速度','moving_front','expo24 speed24'),('连续影响 − 激活指示','moving_front','expo24 active24'),('连续影响 − 同权重删除','moving_front','expo24 expo24:noImpact')])
fig.subplots_adjust(left=.183,right=.928,top=.81,bottom=.145,wspace=.84,hspace=.56)
fig.text(.035,.92,'TaskFlow-WM    /    V24     目标保持、约束执行与响应增量',fontsize=21,fontweight='bold')
fig.text(.036,.862,'配对 ADE 差值（mm）    •    负值有利于前项    •    三种子场景等权均值与 95% 重采样区间    •    各面板横轴不同',fontsize=12)
fig.text(.036,.041,'强基线为 V23 JointAdapter。可行替代仅在触发条件满足时改选对象。区间条件于三个训练种子，未校正多重比较。',fontsize=11,color='#496279')
fig.savefig(out/'R24-evidence.png',dpi=165)
