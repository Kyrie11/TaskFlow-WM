"""Run with path to extracted R16 archive as positional argument."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.ticker as ticker
R=Path(sys.argv[1]);o=Path(__file__).parent/'out';o.mkdir(exist_ok=True)
root=R/'round16';dirs=[root/p for p in ('matched/jobs/confirm15','matched/jobs/screen','wide/jobs/zone_val')]
def read(p):return json.loads(p.read_text())
frames=[];check={};timing=[]
for d in dirs:
    s=pd.read_csv(d/'summary.csv');p=pd.read_csv(d/'paired.csv')
    frames.append(s)
    m=s.set_index(['split','group','arm','seed'])
    assert m.index.is_unique
    errors=[];diffs=[];worst=0
    for row in p.itertuples():
        arms=row.contrast.split()
        values=[]
        for seed in str(row.seeds).split():
            val=sum(sign*m.at[(row.split,row.group,k,int(seed)),row.metric] for k,sign in zip(arms,[1,-1,-1,1]))
            values.append(val)
        errors.append(abs(sum(values)/len(values)-row.delta))
        worst=max(worst,max(abs(np.array(values)-np.fromstring(str(row.per_seed),sep=' '))))
        if row.metric in ['ade','energy','speed','onset_ibs','reset_brier19'] and row.group in ['all','compete','front','moving_change','group_replacement','shared','at_shared','risk19']:
            diffs.append(row._asdict())
    assert np.isfinite(errors).all() and max(errors)<1e-9
    pd.DataFrame(diffs).drop(columns='Index').to_csv(o/(d.name+'_key.csv'),index=False)
    cfg=read(d/'plan.json')
    for k,opt in cfg['jobs'].items():
        b=d/k;c=read(b/'config.json')
        assert all(c[key]==cfg[key] for key in ['code_sha','data_sha','index_hash'])
        j=pd.read_json(b/'train.jsonl',lines=True)
        assert len(j)==c['epochs']
        timing.append(dict(queue=d.name,job=k,hours=j.seconds.sum()/3600,peak_mb=j.peak_mb.max(),best_epoch=read(b/'done.json')['epoch'],updates=c['updates'],**{f'ep{r.epoch}':r.seconds for r in j.itertuples()}))
    check[d.name]={'runs':len(cfg['jobs']),'rows':len(p),'max_delta_error':max(errors),'max_seed_rounding':worst}
pd.DataFrame(timing).to_csv(o/'timing.csv',index=False)
(o/'audit.json').write_text(json.dumps(check,indent=2));print(check)
c,s,w=frames
f=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if f.exists():plt.rcParams['font.family']=FontProperties(fname=str(f)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
navy='#132f45';teal='#008879';red='#c34d34';gray='#6a7e90';blue='#356dbc'
fig,axes=plt.subplots(2,2,figsize=(14.8,9.8))
fig.subplots_adjust(left=.095,right=.975,bottom=.095,top=.832,wspace=.28,hspace=.44)
fig.text(.055,.941,'TaskFlow-WM    /    第七轮证据复核',size=21,color=navy,weight='bold')
fig.text(.055,.897,'左上为原始训练库的留出路口。右上为 wide 验证集。下排是 matched 的三种子复核与单种子诊断。',size=12,color=gray)
def axis(ax,title,vert=False):
    ax.set_title(title,loc='left',color=navy,size=13,pad=13,weight='bold')
    ax.grid(axis='y' if vert else 'x',color='#e1e9ee');ax.set_axisbelow(True);ax.tick_params(length=0,labelcolor=navy,pad=6)
g=read(root/'graph2000/graph.json')['observed_xy']['withheld_junction_diagnostic_only']
ax=axes[0,0];axis(ax,'A    94 个实际平面横穿车对中，候选位置命中数')
for i,(k,color) in enumerate([(1,navy),(8,teal)]):
    z=[g['xy_'+a+'_at'+str(k)] for a in ['current','successor','broad','distance']]
    bar=ax.barh(np.arange(4)+.17*(2*i-1),z,.29,color=color,label='Top '+str(k));ax.bar_label(bar,padding=4)
ax.set_yticks(range(4),['当前段','单起点后继','多起点后继','65 m 弧长']);ax.invert_yaxis();ax.set_xlim(0,60);ax.legend(frameon=False,ncol=2,loc='upper right')
ax=axes[0,1];axis(ax,'B    t10 共享点组，同权重开启分支的误差差值（mm）')
p=pd.read_csv(dirs[2]/'paired.csv')
for i,(arm,color) in enumerate([('base-zmask',red),('base-zone',teal)]):
    q=p[(p.contrast==arm+' '+arm+'@base-off')&(p.group=='at_shared')].set_index('metric').loc[['ade','energy']]*1
    v=q[['delta','lo','hi']].values.T*1000
    ax.errorbar(v[0],np.arange(2)+.10*(2*i-1),xerr=[v[0]-v[1],v[2]-v[0]],color=color,marker='o',capsize=4,lw=2,ls='none',label=arm)
ax.axvline(0,color=gray,lw=1);ax.set_yticks([0,1],['ADE','Energy']);ax.set_ylim(1.5,-.4);ax.legend(frameon=False,ncol=2,loc='lower right')
ax=axes[1,0];axis(ax,'C    多候选组，Oracle 减 Base 的 ADE（mm）',True)
for i,(sp,color) in enumerate([('test_id',blue),('test_ood',teal)]):
    q=c[(c.split==sp)&(c.group=='compete')].pivot(index='seed',columns='arm',values='ade')
    v=(q['oracle-off']-q['base-off'])*1000
    bars=ax.bar(np.arange(3)+.18*(i*2-1),v,.32,color=color,label=sp);ax.bar_label(bars,fmt='%.2f',padding=3)
ax.set_xticks(range(3),['Seed 17','Seed 29','Seed 43']);ax.axhline(0,color=gray,lw=1);ax.legend(frameon=False);ax.set_ylim(-6,22)
ax=axes[1,1];axis(ax,'D    跟驰组，开启响应分支后的末端绝对误差变化（mm）')
for i,(key,color) in enumerate([('longitudinal_abs20',teal),('lateral_abs20',red)]):
    z=s[s.group=='front'].set_index('arm')[key]
    names=['base-linear','base-mem','online-task','history-task']
    vals=[(z[a]-z[a+'@'+a.split('-')[0]+'-off'])*1000 for a in names]
    bars=ax.barh(np.arange(4)+.17*(2*i-1),vals,.30,color=color,label=['纵向','横向'][i]);ax.bar_label(bars,fmt='%+.1f',padding=3)
ax.set_yticks(range(4),names);ax.set_xlim(-14,32);ax.invert_yaxis();ax.axvline(0,color=gray,lw=1);ax.legend(frameon=False,ncol=2,loc='center right',bbox_to_anchor=(1,.65))
fig.text(.055,.026,'A 的容差为 3 m，未排除异层。B 的线段为原表的场景重采样 95% 区间。B、D 均与同一模型关闭该分支比较，正值表示误差增加。',color=gray)
fig.savefig(o/'R16-evidence.png',dpi=155);plt.close()
