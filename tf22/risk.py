"""Factual replay only. Scores logged ego versus predicted others at fixed horizon.
No action search, no synthetic cost labels. XY comparisons cannot establish safety.
"""
import json,os,hashlib,argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
from tf21.footprint import margin
from tf20.report import boot

def key(x):return hashlib.sha256(x.encode()).hexdigest()[:20]
def gaps(y,p,size):
    return margin(y[:,:,:1,:3],p[:,:,1:,:3],size[:,None,:1,0],size[:,None,:1,1],size[:,None,1:,0],size[:,None,1:,1]).min(1)
def summarize(t,out):
    rows=[]
    for g,d in t.groupby('group'):
        for m in ['gap_mae','cost_mae','near_brier','near_miss','near_false','near_obs','near_pred','argmin_hit']:
            tab=d.pivot(index='key',columns='arm',values=m)
            if tab.isna().any().any():raise ValueError('unpaired risk scores')
            for ref in ['base-off','refresh-maint','forced-maint']:
                if ref not in tab:continue
                for a in tab:
                    v=(tab[a]-tab[ref]).values
                    rows.append([g,m,a,ref,len(tab),tab[a].mean(),v.mean(),*boot(v)])
    pd.DataFrame(rows,columns='group metric arm ref scenes mean delta lo hi'.split()).to_csv(out/'risk22.csv',index=False)
def main():
    import torch
    from taskflow.common import move
    from taskflow.model import rollout
    from tf22.experiment import build,data,prepare
    p=argparse.ArgumentParser();p.add_argument('--queue',type=Path,required=True);p.add_argument('--seed',type=int,default=17)
    a=p.parse_args();rows=[];meta=None
    for name in ('base-off','direct-off','base-nom','base-rest','refresh-off','refresh-maint','base-core','base-copy','base-yaw','base-noyaw','refresh-range','dual-maint','forced-maint','dual-rescue','refresh-level','refresh-pulse'):
        d=a.queue/(name+'_'+str(a.seed))
        if not (d/'done.json').is_file():
            if name=='base-off':raise FileNotFoundError(d)
            continue
        c=json.loads((d/'config.json').read_text())
        v=[c[k] for k in ('data_sha','index_hash','code_sha','seed','splits','train_ids_sha')]
        assert c['splits']=='val' and (meta is None or v==meta)
        meta=v
        q=SimpleNamespace(**c);q.workers=0
        net=build(q.ref,q.surface,q.hidden,q.jerk).cuda().eval()
        net.load_state_dict(torch.load(d/'best.pt',map_location='cuda',weights_only=True)['state'])
        with torch.no_grad():
            for raw in data(q,'val'):
                b,_,_=prepare(net,move(raw,'cuda'))
                pred=rollout(net,b,10,20)['x'].cpu().numpy()
                y=raw['x'][:,11:31].numpy();size=raw['size'].numpy()
                obs=gaps(y,y,size);sim=gaps(y,pred,size)
                ok=raw['valid'][:,10:31].numpy().all(1);valid=ok[:,1:]&ok[:,:1]
                for j,scene in enumerate(raw['sid']):
                    mask=valid[j]
                    if not mask.any():continue
                    v=obs[j,mask];w=sim[j,mask];r=v.min();u=w.min()
                    for group,keep in [('all',True),('near10',np.min(np.linalg.norm(raw['x'][j,10,1:,:2].numpy()[mask]-raw['x'][j,10,0,:2].numpy(),axis=1))<25)]:
                        if keep:rows.append([key(scene),name,group,abs(r-u),abs(max(0,2-r)-max(0,2-u)),int((r<=2)!=(u<=2)),int(r<=2 and u>2),int(r>2 and u<=2),int(r<=2),int(u<=2),int(v.argmin()==w.argmin())])
    t=pd.DataFrame(rows,columns='key arm group gap_mae cost_mae near_brier near_miss near_false near_obs near_pred argmin_hit'.split())
    dest=a.queue/('risk_'+str(a.seed));dest.mkdir(exist_ok=True)
    summarize(t,dest);t.to_csv(dest/'risk_scene.csv',index=False)
if __name__=='__main__':
    from .common import R
    import sys
    if sys.argv[1:]==['pool']:
        root=R/'round22/matched/jobs/main'
        frames=[pd.read_csv(root/f'risk_{i}/risk_scene.csv',dtype={'key':str}).assign(seed=i) for i in [17,29,43]]
        t=pd.concat(frames)
        gr=t.groupby(['key','arm','group'])
        assert (gr.seed.nunique()==3).all() and t.arm.nunique()==16
        summarize(gr.mean(numeric_only=True).reset_index(),root)
    else:main()
