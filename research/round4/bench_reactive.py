"""Synthetic serial/fast numerical check, excluding dataset writing and per-metric bootstrap."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from types import SimpleNamespace as NS
from taskflow.fast_eval import serial,batches
from taskflow.model import WorldModel
from taskflow.synthetic import item
from taskflow.profile_v13 import matched_pair
torch.set_num_threads(1);torch.manual_seed(17)
def bench():
    ds=[item(200017+i) for i in range(6)]
    result=[]
    with torch.no_grad():
        for matched,mode in [(False,'v11_exposure'),(True,'v2b_feature_persistent')]:
            a=NS(scene_batch=6,max_scenes=6,samples=4,horizon=20,matched=matched,profile_suite=False,seed=17)
            m=WorldModel(mode).eval()
            profiles=list(zip('AB',matched_pair() if matched else [-2.,2.]))
            vals=[];times=[]
            for func in [serial,batches]:
                t=time.perf_counter()
                vals.append(np.stack([pred for _,q in func(m,ds,a,'cpu',torch.Generator().manual_seed(17),profiles) for _,truth,pred in q]))
                times.append(time.perf_counter()-t)
            err=abs(vals[0]-vals[1]);np.testing.assert_allclose(*vals,atol=5e-5,rtol=1e-5)
            result.append(dict(mode=mode,matched=matched,serial=times[0],batched=times[1],ratio=times[0]/times[1],max_abs=err.max().item(),velocity_max_abs=err[...,3].max().item()))
    return result
if __name__=='__main__':print(json.dumps(bench(),indent=2))
