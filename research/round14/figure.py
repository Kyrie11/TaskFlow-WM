from pathlib import Path
import pandas as pd,sys,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():mpl.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
mpl.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':'#19334a','xtick.color':'#496279','ytick.color':'#19334a'})
out=Path(__file__).parent
old=pd.read_csv(Path(sys.argv[1])/'paired.csv')
new=pd.read_csv(out/'paired24.csv')
def get(g,k):
    for df,col,f in [(new,'mean',1),(old,'delta',1000)]:
        v=df[(df.group==g)&(df.contrast==k)&(df.metric=='ade')]
        if len(v):return v.iloc[0][[col,'lo','hi']].to_numpy(float)*f
    raise ValueError(k)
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
panel(axes[0,0],'01   任务特征与训练路径  ·  459 场',[
('完整 − 复制几何','all','base copy'),('仅 25% 训练，同上','all','smallBase smallCopy'),('Cut − Joint','all','cut joint'),('Modular − Cut','all','modular cut')])
panel(axes[0,1],'02   身份与维持约束  ·  56 场换绑',[
('正确 − 空，维持开','new','focal true-empty on'),('正确 − 空，维持关','new','focal true-empty off'),('单车交互','new','focal true-empty interaction'),('在线接管交互','exit_new','dual:new dual dual:newNoMaint dual:noMaint')])
panel(axes[1,0],'03   接管与执行  ·  56 场换绑',[
('接管 − Dual','exit_new','dual:new dual'),('逐对象读出 − Dual','exit_new','dual:branch dual'),('持续加瞬态 − 持续','exit_new','jointAdapter level'),('接管加分支 − 持续加瞬态','exit_new','dual:both jointAdapter')])
panel(axes[1,1],'04   Exposure  ·  208 场移动跟驰',[
('影响量 − 速度','moving_front','impact speed'),('影响量 − 激活指示','moving_front','impact support'),('影响量 − 同权重删除','moving_front','impact impact:drop'),('影响量 − 同权重反号','moving_front','impact impact:reverse')])
fig.subplots_adjust(left=.174,right=.93,top=.815,bottom=.145,wspace=.81,hspace=.54)
fig.text(.035,.925,'TaskFlow-WM    /    V23     预测变化何时转化为轨迹收益',fontsize=21,fontweight='bold')
fig.text(.036,.864,'场景等权的配对 ADE 差值（mm）    •    点为三种子均值，横线为场景重采样 95% 区间    •    负值有利于前项，各图横轴尺度不同',fontsize=12)
fig.text(.036,.047,'单车三种子取上传汇总，明细缺种子 29。交互为开启维持项时的差值减去关闭时的差值。区间未作多重校正。',fontsize=11,color='#496279')
fig.savefig(out/'R23-evidence.png',dpi=165)
