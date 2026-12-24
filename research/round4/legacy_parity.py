import torch,numpy as np
from taskflow.model import train_loss,WorldModel,rollout
from taskflow.synthetic import item
from taskflow.modes import V11_MODES,V13_MODES,V2A_MODES,V2B_MODES,V2C_MODES
from torch.utils.data import default_collate
import sys
d=default_collate([{k:v for k,v in item(i).items() if k not in ('layout','sid')} for i in range(3)])
torch.set_num_threads(1)
results={}
for m in V11_MODES+V13_MODES+V2A_MODES+V2B_MODES+V2C_MODES:
 torch.manual_seed(17)
 model=WorldModel(m,32)
 x=rollout(model,d,10,6)['x'].detach()
 loss,_=train_loss(model,d,10,4);loss.backward()
 results[m]=np.concatenate([x.numpy().flatten(),np.array([float(loss.detach())]),torch.cat([q.grad.flatten() for q in model.parameters() if q.grad is not None]).numpy()])
with open(sys.argv[1],'xb') as f:np.savez(f,**results)
