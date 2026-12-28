"""Single-actor paired test. Force one logged confirmation time and change only
the focal actor's mark and/or maintenance term from that decision onwards."""
import torch,pandas as pd
from taskflow.model import rollout
from taskflow.common import move
from tf22.model import prepare,event_targets
from tf22.risk import key

@torch.no_grad()
def run(net,dl,out,smoke):
    rows=[];net.eval();net.probe15.test='normal'
    for batch,raw in enumerate(dl):
        b,q,_=prepare(net,move(raw,'cuda'))
        event,risk,_=event_targets(q,b,19)
        hit=event&risk;lab=(q['series'][:,11:30]*hit).sum(1)
        ok=hit.any(1)&b['valid'][:,10:31].all(1)&((lab==0)|q['active17'].gather(1,(lab-1).clamp_min(0)))
        for ix in ok.nonzero().split(16):
            if not len(ix):continue
            i,k=ix.T;j=torch.arange(len(k),device=i.device)
            z={nm:(v[i] if torch.is_tensor(v) else [v[t] for t in i.tolist()]) for nm,v in b.items()}
            who=torch.zeros_like(ok[i]);who[j,k]=True
            y=z['x'][j,11:31,k,:2];t=hit.long().argmax(1)[i,k]+1;label=lab[i,k]
            z.update(force20=who,boundary23=t[:,None])
            for name,l,at in [('true',label,t),('empty',0*label,t),('pin',-torch.ones_like(label),t+99)]:
                z.update(when20=at[:,None].expand_as(who),what20=l[:,None].expand_as(who))
                for on in [0,1]:
                    z['mute23']=who if not on else torch.zeros_like(who)
                    r=rollout(net,z,10,20);err=(r['x'][j,:,k,:2]-y).norm(dim=-1)
                    # t is the zero-based action index after the confirmed transition
                    val=torch.stack([k,t,label,err.mean(1),r['u'][j,t,k,0],r['u'][j,t,k,1],err[:,-1]],-1)
                    for sid,(slot,tick,d,ade,a,curv,fde) in zip(z['sid'],val.cpu().tolist()):
                        rows.append([key(sid),int(slot),int(tick),int(d),name,on,ade,a,curv,fde])
        if smoke and batch==1:break
    if not smoke:assert len(rows)==355*6,len(rows)
    pd.DataFrame(rows,columns='key slot tick label path maint ade accel curvature fde'.split()).to_csv(out/'focal.csv.gz',index=False)
