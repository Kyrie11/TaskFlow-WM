"""Reusable V19/V20 val diagnostics. One focal intervention per copy; no training."""
import argparse,hashlib,json,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,torch
from taskflow.physics import step
from taskflow.model import rollout
from taskflow.common import move
from .experiment import build,data,prepare,event_targets,aligned
from .report import boot

def read(d):return json.loads(d.read_text())
def sha(module):
    h=hashlib.sha256()
    for k in ['taskflow',module]:
        for f in sorted((Path(__file__).resolve().parents[1]/k).glob('*.py')):h.update(f.read_bytes())
    return h.hexdigest()
def restore(d,ck):
    c=read(d/'config.json')
    if c['code_sha'] not in HASHES or not (d/'done.json').is_file():raise ValueError(d)
    opts=SimpleNamespace(**c);opts.workers=0;opts.eval_batch=12
    net=build(c['ref'],c['surface'],c['hidden'],c['jerk']).cuda().eval()
    v=torch.load(d/(ck+'.pt'),map_location='cuda',weights_only=True)
    net.load_state_dict(v['state'])
    return opts,net,v['epoch']
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:20]

def integrate(x,a,k):
    seq=[]
    for j in range(20):
        x=step(x,torch.stack([a[:,j],k[:,j]],-1));seq.append(x)
    return torch.stack(seq,1)
def curvature(U,V,ck,rows):
    u,M,em=restore(U,ck);v,C,ec=restore(V,ck)
    assert all(getattr(u,k)==getattr(v,k) for k in ('seed','data_sha','index_hash','train_ids_sha','code_sha'))
    for raw in data(u,'val'):
        b,q,_=prepare(M,move(raw,'cuda'))
        y=b['x'][:,11:31];ok=b['valid'][:,10:31].all(1);ok[:,0]=False
        m=rollout(M,b,10,20);c=rollout(C,b,10,20)
        xx=m['pre'][:,0];yaw=xx[...,2]
        for i,aa in enumerate([m,c]):
            for j,kk in enumerate([m,c]):
                xy=integrate(xx,aa['u'][...,0],kk['u'][...,1])
                if i==j:torch.testing.assert_close(xy[ok[:,None].expand(-1,20,-1)],aa['x'][ok[:,None].expand(-1,20,-1)],atol=1e-4,rtol=1e-5)
                e=xy[...,:2]-y[...,:2]
                lat=(e[...,1]*yaw[:,None].cos()-e[...,0]*yaw[:,None].sin()).abs()
                scores=torch.stack([e.norm(dim=-1).mean(1),lat[:,4],lat[:,9],lat[:,14],lat[:,19],
                         (m['u'][...,1]-c['u'][...,1]).abs().mean(1)],-1)
                for group,z in [('all',ok),('moving_change',ok&(q['group']==2)&(b['x'][:,10,:,3]>1))]:
                    a=(scores*z[...,None]).sum(1)/z.sum(1,keepdim=True).clamp_min(1)
                    for r in np.where(z.any(1).cpu().numpy())[0]:
                        rows.append([u.seed,ck,em,ec,key(b['sid'][r]),group,'MC'[i]+'MC'[j],*a[r].tolist()])
def focal(d,rows,ck='best'):
    a,net,epoch=restore(d,ck)
    for raw in data(a,'val'):
        b,q,_=prepare(net,move(raw,'cuda'))
        event,risk,_=event_targets(q,b,19)
        hit,_,yes,wrong,contrast=aligned.labels(q,b,event,risk)
        times=hit.long().argmax(1)+1
        mask=b['valid'][:,10:31].all(1)&contrast
        pairs=mask.nonzero()
        for sl in pairs.split(8):
            if not len(sl):continue
            idx,k=sl.T
            j=torch.arange(len(idx),device=idx.device)
            z={nm:(v[idx] if torch.is_tensor(v) else [v[i] for i in idx.tolist()]) for nm,v in b.items()}
            who=torch.zeros_like(mask[idx]);who[j,k]=True
            y=z['x'][j,11:31,k,:2];t=times[idx,k]
            label=yes[idx,k];bad=wrong[idx,k]
            moving=q['mobile17'][idx,k]
            def run():
                r=rollout(net,z,10,20)
                return r['x'][j,:,k,:2],r
            online,r=run()
            # Both plausible in the online predicted state at the same proxy boundary?
            from taskflow.episodes15 import candidates
            can,_=candidates(r['x'][j,t-1],z['valid'][:,10])
            both=can[j,k,label-1]&can[j,k,bad-1]
            for tag,l,offset in [('online',None,0),('pin',-1,99),('null',0,0),('wrong',bad,0),('clock',-1,0),('true',label,0),('late',label,2),('early',label,-2)]:
                pred=online
                if l is not None:
                    z.update(force20=who,when20=(t+offset)[:,None].expand_as(who),what20=torch.full_like(who,l,dtype=torch.long) if isinstance(l,int) else l[:,None].expand_as(who))
                    pred,_=run()
                err=(pred-y).norm(dim=-1)
                ix=torch.arange(20,device=t.device)[None]-t[:,None]
                def window(start):
                    return torch.where(t+start+5<=20,((ix>=start)&(ix<start+5)).mul(err).sum(1)/5,float('nan'))
                result=torch.stack([err.mean(1),window(0),window(5),t.float(),both.float(),moving.float()],1).cpu().numpy()
                for i,v in enumerate(result):
                    rows.append([a.seed,d.name.rsplit('_',1)[0],ck,epoch,key(z['sid'][i]),int(k[i]),tag,*v])
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--home',type=Path,default=Path(os.getenv('TF_HOME','/data0/senzeyu2/TaskFlow-WM')))
    p.add_argument('--old',action='store_true');p.add_argument('--name',default='main');p.add_argument('--seeds',nargs='+',type=int,default=[17,29,43])
    args=p.parse_args();root=args.home/'runs';out=root/'round20'/('old' if args.old else 'focus_'+args.name);out.mkdir(parents=True,exist_ok=True)
    global HASHES
    HASHES={sha('tf19' if args.old else 'tf20')}
    rows=[];switch=[];missing=[]
    for seed in args.seeds:
        base=(root/'round19/matched/jobs'/('screen' if seed==17 else 'gradients')) if args.old else root/'round20/matched/jobs'/args.name
        d=lambda name:base/(name+'_'+str(seed))
        if args.old or (d('mark-off')/'best.pt').exists():
            for ck in (['best'] if args.old else ['best','last']):
                if all((d(m)/(ck+'.pt')).exists() for m in ('mark-off','cut-off')):curvature(d('mark-off'),d('cut-off'),ck,rows)
                else:missing.append(str(d('mark-off'))+' or Cut '+ck)
        for name in (['cut-off'] if args.old else ['prior-off','prior-maint','rule-off','cut-off']):
            if not (d(name)/'best.pt').is_file():
                if args.old:missing.append(str(d(name)))
                continue
            for ck in (['best'] if args.old else ['best','last']):
                if ck=='last' and read(d(name)/'done.json')['epoch']==read(d(name)/'config.json')['epochs']:continue
                focal(d(name),switch,ck)
        print('factor',seed,len(rows),len(switch),flush=True)
    if rows:pd.DataFrame(rows,columns='seed checkpoint epochM epochC key group path ade lat5 lat10 lat15 lat20 dk'.split()).to_csv(out/'curvature20.csv',index=False)
    if switch:pd.DataFrame(switch,columns='seed arm checkpoint epoch key slot path ade post1 post2 tick both mobile'.split()).to_csv(out/'focal20.csv',index=False)
    (out/'factor20.json').write_text(json.dumps(dict(missing=missing,curvature=len(rows),focal=len(switch),requested=args.seeds,sha=list(HASHES)),indent=2))
if __name__=='__main__':main()
