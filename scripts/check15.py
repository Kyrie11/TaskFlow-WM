"""Run before training on actual local WOMD. No optimizer steps or generated scenes."""
import torch,argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from taskflow.common import setup,move
from taskflow.oracle15 import build,prepare,auxiliary
from taskflow.model import rollout,train_loss
from taskflow.episodes15 import Joined,check_source
from taskflow.filter15 import infer
from torch.utils.data import default_collate

p=argparse.ArgumentParser()
p.add_argument('--data',required=True);p.add_argument('--index',required=True)
p.add_argument('--device',default='cpu')
a=p.parse_args();check_source(a.data);dev=setup(17,a.device)
ds=Joined(a.data,'train',a.index)
raw=move(default_collate([ds[i] for i in range(min(6,len(ds)))]),dev)
assert raw['q_target'].ge(0).any(),'No assigned references in first batch; inspect coverage'
for r,s in [('base','off'),('oracle','task'),('online','linear'),('refresh','off')]:
    net=build(r,s,32).to(dev)
    b,q,logits=prepare(net,raw)
    if r in ('base','online','refresh'):
        altered={k:v for k,v in raw.items()}
        altered['q_target']=torch.zeros_like(q['target'])
        altered['x']=raw['x'].clone();altered['x'][:,11:]=0.
        torch.testing.assert_close(b['ref15'],prepare(net,altered)[0]['ref15'])
    with torch.no_grad():
        net.cache15=False
        u=rollout(net,b,10,5)
        net.cache15=True
        v=rollout(net,b,10,5)
        for key in ('x','mu','log','u'):
            torch.testing.assert_close(u[key],v[key],rtol=2e-5,atol=2e-5)
    loss,_=train_loss(net,b,10,5,'measurement')
    if logits is not None:loss=loss+.05*auxiliary(logits,q['target'])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
    print(r,s,'ok',float(loss.detach()))

