"""Pre-specified best vs last and noise axes. Reuse original V20 checkpoints only."""
import numpy as np,pandas as pd,json
from types import SimpleNamespace
from .common import R,source,code
from tf20.report import boot
def main():
    from taskflow.model import rollout
    from taskflow.fast_eval import duplicate
    from taskflow.common import move
    from tf20.factor import restore,key
    from tf20 import factor
    from tf20.experiment import data,prepare,measures
    import torch
    factor.HASHES={code(20)}
    rows=[]
    dest=R/'round22/scale';dest.mkdir(exist_ok=True,parents=True)
    for seed in (17,29,43):
        for arm in ['base-off','refresh-maint','prior-maint']:
            d=(R/'round20/matched/jobs/main' if seed==17 else R/'round21/replication/matched/jobs/rep')/(arm+'_'+str(seed))
            epoch=json.loads((d/'done.json').read_text())['epoch']
            for ck in ['best','last']:
                if ck=='last' and epoch==12:continue
                a,net,turn=restore(d,ck);a.eval_batch=16
                streams=[torch.Generator(device='cuda').manual_seed(n) for n in (17,1736,1737)]
                for raw in data(a,'val'):
                    b,q,_=prepare(net,move(raw,'cuda'));y=b['x'][:,11:31];ok=b['valid'][:,10:31].all(1);ok[:,0]=False
                    r=rollout(net,b,10,20)
                    B,N=ok.shape;S=8
                    noise=torch.randn((S,B,20,N,2),generator=streams[0],device='cuda')
                    c=duplicate(b,S)
                    c['reset_uniform']=torch.rand((S*B,N),generator=streams[1],device='cuda')
                    if arm=='prior-maint':c['mark_uniform']=torch.rand((S*B,N),generator=streams[2],device='cuda')
                    for u,v in [(1.,1.),(.5,1.),(1.,.5),(.5,.5)]:
                        x=rollout(net,c,10,20,noise=(noise*noise.new_tensor([u,v])).flatten(0,1))['x'].unflatten(0,(S,B))
                        z=measures(r['x'],y,r['pre'],ok[:,None].expand(-1,20,-1),x)
                        for g,m in [('all',ok),('change',ok&(q['group']==2)&(b['x'][:,10,:,3]>1))]:
                            score=torch.stack([z['ade'],z['energy']],-1)
                            val=(score*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)
                            for i in m.any(-1).nonzero().flatten().tolist():
                                for name in (['best','last'] if epoch==12 else [ck]):
                                    rows.append([seed,arm,name,turn,u,v,g,key(b['sid'][i]),*val[i].tolist()])
                print(seed,arm,ck,turn,flush=True)
    t=pd.DataFrame(rows,columns='seed arm ck epoch a k group key ade energy'.split())
    t.to_csv(dest/'scale_scene22.csv.gz',index=False)
    res=[]
    for key0,s in t.groupby(['group','a','k','ck']):
        for m in ['ade','energy']:
            v=s.pivot(index=['key','seed'],columns='arm',values=m)
            assert not v.isna().any().any()
            for arm in ('refresh-maint','prior-maint'):
                q=(v[arm]-v['base-off']).unstack();assert q.shape[1]==3 and not q.isna().any().any()
                d=q.mean(1).values
                res.append([*key0,m,arm,len(d),*q.mean(0).tolist(),d.mean(),*boot(d)])
    pd.DataFrame(res,columns='group a k ck metric arm scenes s17 s29 s43 mean lo hi'.split()).to_csv(dest/'scale22.csv',index=False)
if __name__=='__main__':
    import torch
    with torch.no_grad():main()
