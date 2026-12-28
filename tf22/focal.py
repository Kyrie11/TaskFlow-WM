"""Observed open and new exits. Re-evaluate old matched arms for paired interaction intervals."""
from pathlib import Path
import os,sys,json
import pandas as pd,numpy as np
from tf20.report import boot
from .common import R,code
def summary(t,root):
    out=[]
    for (g,met),r in t.melt(id_vars='key slot seed arm group path'.split(),value_vars=['ade','post1','post2'],var_name='metric').groupby(['group','metric']):
        v=r.pivot(index=['key','slot','seed'],columns=['arm','path'],values='value')
        effects={}
        for a in v.columns.get_level_values(0).unique():
            for k,l in [('null','pin'),('true','null'),('clock','online'),('true','clock'),('true','online'),('true','pin'),('true','early'),('true','late'),('true','wrong')]:
                if g.startswith('open') and k=='true' and l=='null':continue
                if (a,k) in v and (a,l) in v:effects[a+' '+k+'-'+l]=v[a,k]-v[a,l]
        if g=='legacy':
            for kind in ['prior','rule']:
                for m in ['true-null','true-wrong','true-online']:
                    effects[kind+' maint-minus-off '+m]=effects[kind+'-maint '+m]-effects[kind+'-off '+m]
        for name,diff in effects.items():
            z=diff.dropna().groupby(level=['key','seed']).mean().unstack()
            if z.empty:continue
            assert not z.isna().any().any() and len(z.columns)==t.seed.nunique()
            x=z.mean(1).values
            out.append([g,met,name,len(z),len(x[x<0]),x.mean(),*boot(x),np.median(x),' '.join(map(str,z.mean(0)))])
    pd.DataFrame(out,columns='group metric contrast scenes improved mean lo hi median per_seed'.split()).to_csv(root/'focal22.csv',index=False)
def main():
    import torch
    from taskflow.common import move
    from taskflow.model import rollout
    from tf20 import factor
    from tf22.experiment import data,prepare,build,event_targets
    from types import SimpleNamespace
    qroot=R/'round22/matched/jobs/main'
    out=R/'round22/focal';out.mkdir(exist_ok=True,parents=True)
    factor.HASHES={code(20)}
    seeds=sorted({c['seed'] for c in json.loads((qroot/'plan.json').read_text())['jobs'].values()})
    old=R/'round21/replication/focal20.csv'
    if old.exists():
        v=pd.read_csv(old,keep_default_na=False,na_values=['','nan'],dtype={'key':str})
    else:
        rows=[]
        for seed in seeds:
            for arm in ('prior-maint','prior-off','rule-maint','rule-off'):
                base=R/'round20/matched/jobs/main' if seed==17 and arm!='rule-maint' else R/'round21/replication/matched/jobs/rep'
                factor.focal(base/(arm+'_'+str(seed)),rows)
        v=pd.DataFrame(rows,columns='seed arm checkpoint epoch key slot path ade post1 post2 tick both mobile'.split())
    v=v[(v.tick<=10)&v.seed.isin(seeds)&(v.checkpoint=='best')].copy();v['group']='legacy'
    assert len(v)==66*8*4*len(seeds)
    cols='key slot seed arm group path ade post1 post2'.split()
    rows=[]
    for seed in seeds:
        d=qroot/f'dual-maint_{seed}'
        c=json.loads((d/'config.json').read_text())
        assert c['code_sha']==code(22) and (d/'done.json').exists()
        a=SimpleNamespace(**c);a.workers=0
        net=build(a.ref,a.surface,a.hidden,a.jerk).cuda().eval()
        net.load_state_dict(torch.load(d/'best.pt',map_location='cuda',weights_only=True)['state'])
        for raw in data(a,'val'):
            b,q,_=prepare(net,move(raw,'cuda'))
            ev,rsk,_=event_targets(q,b,19);hit=ev&rsk
            dest=(q['series'][:,11:30]*hit).sum(1)
            possible=(dest==0)|q['active17'].gather(1,(dest-1).clamp_min(0))
            valid=b['valid'][:,10:31].all(1)&hit.any(1)&possible
            for ix in valid.nonzero().split(16):
                if not len(ix):continue
                i,k=ix.T;j=torch.arange(len(k),device=k.device)
                z={nm:(val[i] if torch.is_tensor(val) else [val[l] for l in i.tolist()]) for nm,val in b.items()}
                who=torch.zeros_like(valid[i]);who[j,k]=True
                y=z['x'][j,11:31,k,:2];t=hit.long().argmax(1)[i,k]+1
                label=dest[i,k];neg=torch.full_like(label,-1)
                for tag,l,dt in [('online',None,0),('pin',neg,99),('null',label*0,0),('clock',neg,0),('true',label,0),('early',label,-2),('late',label,2)]:
                    if l is not None:z.update(force20=who,when20=(t+dt)[:,None].expand_as(who),what20=l[:,None].expand_as(who))
                    x=rollout(net,z,10,20)['x'][j,:,k,:2]
                    err=(x-y).norm(dim=-1);rel=torch.arange(20,device=k.device)[None]-t[:,None]
                    def window(o):return torch.where(t+o+5<=20,(err*((rel>=o)&(rel<o+5))).sum(1)/5,float('nan'))
                    a0=torch.stack([k,t,label,err.mean(1),window(0),window(5)],1).cpu().numpy()
                    for sid,(slot,when,mark,ade,first,last) in zip(z['sid'],a0):
                        group='new' if mark>0 else 'open'
                        if tag=='late' and when>17:continue
                        for g in [group]+([group+'10'] if when<=10 else []):
                            rows.append([factor.key(sid),int(slot),seed,'dual-maint',g,tag,ade,first,last])
    table=pd.concat([v[cols],pd.DataFrame(rows,columns=cols)],ignore_index=True)
    table.to_csv(out/'focal_scene22.csv.gz',index=False)
    summary(table,out)
    rows=[]
    for ref in ('base-off','refresh-maint'):
        panels=[]
        for seed in seeds:
            f=qroot/(ref+'_'+str(seed))/('val__'+ref+'.csv')
            base=pd.read_csv(f,dtype={'key':str}).query('group=="contest_early"').set_index('key')
            panel=v[v.seed==seed].groupby(['key','arm','path']).ade.mean().unstack(['arm','path'])
            assert sorted(base.index)==sorted(panel.index)
            panels.append(panel.sub(base.ade,axis=0))
        effects=sum(panels)/len(seeds)
        for (arm,path),d in effects.items():
            rows.append([arm,path,ref,len(d),d.mean(),*boot(d.values),d.median()])
    pd.DataFrame(rows,columns='arm path ref scenes delta lo hi median'.split()).to_csv(out/'residual22.csv',index=False)
if __name__=='__main__':
    import torch
    with torch.no_grad():main()
