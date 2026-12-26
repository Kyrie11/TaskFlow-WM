"""Real WOMD only: validate train/score, causal tick and future-label boundary on selected arms."""
import argparse,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch, pandas as pd
from taskflow.common import move,setup
from taskflow.model import rollout,train_loss
from taskflow.oracle15 import auxiliary
from tf20.experiment import data,score
from tf20.model import prepare,build,PRIV,event_loss,EVENTS
p=argparse.ArgumentParser()
p.add_argument('--data',required=True);p.add_argument('--index',required=True)
p.add_argument('--modes',nargs='+',required=True);p.add_argument('--latent');p.add_argument('--prior')
a=p.parse_args();dev=setup(17,'cuda')
a.fixed20=True;a.splits='val';a.eval_batch=2;a.workers=0;a.samples=2;a.seed=17;a.batch=2
# Two probability tables with identical successor marginal but different event times.
from tf20.aligned import full_scores
def clock_score(t):
    hit=torch.arange(19).view(1,19,1)==2
    weights=torch.tensor([[[0.,1.]]])
    values={}
    full_scores([(weights,None)]*19,[torch.full((1,1),50. if j==t else -50.) for j in range(19)],
                {'series':torch.ones(1,31,1)},hit,torch.ones_like(hit),values)
    assert float(values['mass_error19'])<1.e-6
    return float(values['time_joint19'])
assert abs(clock_score(2))<1.e-6 and abs(clock_score(7)-2.)<1.e-6
store={}
with tempfile.TemporaryDirectory() as tmp:
    for mode in a.modes:
        a.ref,surf=mode.split('-')
        key=a.ref if a.ref in ('freeid','latent') else 'main'
        if key not in store:
            ds=data(a,'train').dataset
            import numpy as np
            pos=np.flatnonzero((ds.aux['group']==2).any(1))
            rows=np.r_[pos[:2],np.arange(2)][:2]
            store[key]=torch.utils.data.default_collate([ds[int(i)] for i in rows])
        raw=move(store[key],dev)
        net=build(a.ref,surf,32,.02).to(dev)
        with torch.no_grad():
            net.probe15.res[-1].weight.normal_(0,.01)
            net.probe15.coef.weight.normal_(0,.01)
        b,q,lg=prepare(net,raw)
        assert not any(k.startswith('q_') for k in b)
        loss,_=train_loss(net,b,10,20 if a.ref in ('cut','contextual','split','prior') else 5,'measurement')
        if a.ref in ('cut','contextual','split','prior'):
            from tf20.model import event_targets,marked
            ev,risk,_=event_targets(q,b,19)
            ce=marked.loss(net.probe15,q,ev&risk)
            grad=torch.autograd.grad(ce,tuple(net.parameters()),allow_unused=True,retain_graph=True)
            for (name,_),g in zip(net.named_parameters(),grad):
                if not name.startswith('probe15.mark.'):assert g is None,name
            if a.ref=='split':
                torch.testing.assert_close(torch.stack(net.probe15.traces),torch.stack(net.probe15.bce19))
                gl=torch.autograd.grad(event_loss(net,q,b),tuple(net.parameters()),allow_unused=True,retain_graph=True)
                for (name,_),gg in zip(net.named_parameters(),gl):
                    if not name.startswith(('probe15.rate.','probe15.mark.')):assert gg is None,name
            for pp,(orig,_) in zip(net.probe15.ce18,net.probe15.marks):
                torch.testing.assert_close(pp,orig)
        if lg is not None and a.ref!='unsup':loss=loss+.05*auxiliary(lg,q['target'])
        loss=loss+.1*event_loss(net,q,b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        net.eval()
        with torch.no_grad():
            if a.ref not in PRIV:
                alt=dict(raw)
                alt['x']=raw['x'].clone();alt['x'][:,11:]=0
                for k in ('q_target','q_wrong','q_dv','q_group'):
                    alt[k]=torch.zeros_like(raw[k])
                alt['q_series']=raw['q_series'].clone();alt['q_series'][:,11:]=0
                c,_,_=prepare(net,alt)
                torch.testing.assert_close(b['ref15'],c['ref15'])
                zeros=b['x'].new_zeros((len(q['anchor']),4,2))
                change=zeros.clone();change[:,:,0]=1
                def run(t,u):return rollout(net,t,10,4,ego_actions=u)['u'][:,:,1:]
                normal=run(b,zeros)
                torch.testing.assert_close(normal,run(c,zeros))
                torch.testing.assert_close(normal[:,0],run(b,change)[:,0])
            path=Path(tmp)/(mode+'.csv')
            score(net,[raw],dev,a,path)
            t=pd.read_csv(path)
            assert t[['ade','energy','onset_ibs']].notna().all().all()
            if a.ref in EVENTS:
                for h in (5,10,19):
                    brier=t.loc[t.group==f'risk{h}',f'reset_brier{h}']
                    assert brier.between(0,1).all()
            if a.ref in ('cut','mark','contextual','near','noce','split','rule','soft','prior'):
                assert t.loc[t.group=='risk19','mass_error19'].fillna(1).lt(1e-4).all()
            if a.ref=='mark':
                from tf20.model import event_targets
                from tf20.marked import targets
                y,risk,_=event_targets(q,b,19)
                assert ((y & risk).sum(1)<=1).all()
                z=rollout(net,b,10,20)
                for prob,nearest in net.probe15.marks:
                    torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob[...,0]))
                    torch.testing.assert_close(nearest.sum(-1),torch.ones_like(prob[...,0]))
                for name in ('clock','teacher','uniform','near'):
                    net.probe15.ref=name
                    score(net,[raw],dev,a,Path(tmp)/('replay-'+name+'-'+mode+'.csv'))
        print(mode,'checked',flush=True)
