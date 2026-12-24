"""Check opportunity for binding changes on toy TRUTH paths, not WM trajectories."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from taskflow.synthetic import item,paired
from taskflow.profile_v13 import matched_pair
from taskflow.fast_eval import collate
from taskflow.binding import birth
import torch,numpy as np

def probe():
    counts=dict(non_ego_ticks=0,lane_switch=0,front_switch=0)
    for i in range(64):
        sample=item(200017+i)
        paths=[paired(sample,20,1017+i,agent)[0] for agent in [-2,2,*matched_pair()]]
        q=np.stack([np.concatenate([sample['x'][10:11],r[:19]]) for path in paths for r in path])
        b=collate([sample]*(q.shape[0]*20))
        z=birth(torch.tensor(q.reshape(-1,8,6)),b['valid'][:,10],b)
        for name in ['lane','front']:
            h=z[name].view(-1,20,8)[:,:,1:5]
            counts[name+'_switch']+=int((h[:,1:]!=h[:,:1]).sum())
        counts['non_ego_ticks']+=h[:,1:].numel()
    return counts
if __name__=='__main__':print(json.dumps(probe()))
