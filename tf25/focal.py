"""Post-hoc only. Five decisions, one actor, identical action prefix. No training labels."""
import torch,pandas as pd
from taskflow.model import rollout
from taskflow.common import move
from tf22.model import prepare,event_targets
from tf22.risk import key
@torch.no_grad()
def run(net,dl,out,smoke):
    rows=[];net.eval();p=net.probe15
    for batch,raw in enumerate(dl):
        b,q,_=prepare(net,move(raw,'cuda'))
        ev,risk,_=event_targets(q,b,19)
        hit=ev&risk;lab=(q['series'][:,11:30]*hit).sum(1)
        ok=hit.any(1)&b['valid'][:,10:31].all(1)&((lab==0)|q['active17'].gather(1,(lab-1).clamp_min(0)))
        for ix in ok.nonzero().split(16):
            if not len(ix):continue
            i,k=ix.T;j=torch.arange(len(k),device=i.device)
            z={n:(v[i] if torch.is_tensor(v) else [v[t] for t in i.tolist()]) for n,v in b.items()}
            who=torch.zeros_like(ok[i]);who[j,k]=True
            y=z['x'][j,11:31,k];t=hit.long().argmax(1)[i,k]+1;label=lab[i,k]
            z.update(actor25=who,start25=t[:,None],truth25=label[:,None].expand_as(who))
            names=['online','true','trueHalf','null','old']
            for name in names:
                net.follow24.test=name;p.monitor20=True;p.use20=[]
                r=rollout(net,z,10,20);p.monitor20=False
                pred=r['x'][j,:,k]
                if name=='online':start=r['pre'][j,t,k].clone()
                else:torch.testing.assert_close(r['pre'][j,t,k],start)
                err=(pred[...,:2]-y[...,:2]).norm(dim=-1)
                win=(torch.arange(20,device=t.device)[None]-t[:,None])
                def avg(x,l,u):
                    m=(win>=l)&(win<u)
                    return (x*m).sum(1)/m.sum(1).clamp_min(1)
                def var(d):return torch.stack([v[d] for v in net.track24],1)[j,:,k]
                val=torch.stack([k,t,label,err.mean(1),err[:,-1],avg(err,0,5),avg(err,5,10),
                    r['u'][j,t,k,0],var(5)[j,t],var(3)[j,t],
                    avg((pred[...,3]-y[...,3]).abs(),0,5),avg((pred[...,4]-r['pre'][j,:,k,4]).abs()*10,0,5)],-1)
                for sid,row in zip(z['sid'],val.cpu().tolist()):
                    if row[1]>10:row[6]=float('nan')
                    if row[1]>15:row[5]=row[10]=row[11]=float('nan')
                    rows.append([key(sid),name,*row])
        if smoke and batch==1:break
    if not smoke:assert len(rows)==355*5
    pd.DataFrame(rows,columns='key path slot tick label ade fde first5 next5 accel brake valid_mass speed5 jerk5'.split()).to_csv(out/'focal.csv.gz',index=False)
    net.follow24.test='normal'
