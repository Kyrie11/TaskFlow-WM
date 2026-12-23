"""No checkpoints. Small observable contrast surrogate, separate from Torch WM."""
import sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from taskflow.profile_v13 import exact_toy,same_prefix,projection_checks
from taskflow.synthetic import paired,item

def example(truth):
    # Task: predict per-step velocity response of the first follower F-Z.
    # Features only use realized Ego motion through the previous tick
    # relative to N. No current controls, true agent responses or future.
    de=truth[1,:,0]-truth[0,:,0]
    x=np.vstack((np.zeros(6),de[:-1]))
    s,v,a=x[:,0],x[:,3],x[:,4]
    z=np.column_stack((s,v));raw=a[:,None]
    def lag(x,n):return np.vstack([np.zeros_like(x[:n]),x[:-n]])
    multi=np.column_stack([z,lag(z,2),lag(z,5)])
    hist=np.column_stack([lag(z,i) if i else z for i in range(10)])
    return dict(raw=raw,exposure=z,concat=np.c_[z,raw],multi=multi,
                multi_raw=np.c_[multi,raw],history=hist,history_raw=np.c_[hist,raw]),(truth[1,:,1,3]-truth[2,:,1,3]).astype(float)

def run():
    rng=np.random.default_rng(1201);train=[];test=[];endpoint=[];rpath=[]
    for j in range(256):
        scene=item(400000+j)
        train.append(example(paired(scene,20,4000+j,rng.uniform(-2,2,4).repeat(5))[0]))
    for j in range(64):
        scene=item(200017+j);out,d=exact_toy(scene,1017+j);endpoint.append(d)
        a,b=out
        q=abs((a[1]-a[2])-(b[1]-b[2]))[:,1:5,3]
        rpath.append(q)
        (x,y),(z,w)=map(example,out)
        test.append(({k:x[k]-z[k] for k in x},y-w))
    q=np.array(rpath);y=np.array([y for x,y in train]).reshape(-1);yt=np.stack([y for x,y in test]);errors={'zero':abs(yt).mean(1)}
    for mode in test[0][0]:
        x=np.vstack([x[mode] for x,_ in train]);xt=np.stack([x[mode] for x,_ in test])
        scale=x.std(axis=0).clip(.0001);x=x/scale;xt=xt/scale
        reg=np.full(x.shape[1],5.)
        if mode.endswith('_raw'):reg[-1]=100.
        w=np.linalg.solve(x.T@x+np.diag(reg),x.T@y)
        errors[mode]=abs(xt@w-yt).mean(axis=1)
    boot=rng.integers(64,size=(3000,64))
    pairs={}
    for x,y in [('history_raw','history'),('multi_raw','multi'),('history','multi'),('multi','exposure'),('concat','exposure')]:
        d=errors[x]-errors[y];pairs[x+'-'+y]=[d.mean(),*np.quantile(d[boot].mean(1),[.025,.975])]
    return dict(warning='Controlled toy only. Paired linear regressions on known branch contrasts, not online WM or task truth.',M2=same_prefix(),physics=projection_checks(),M3=dict(n=64,max_endpoint_delta=np.max(endpoint,axis=0).tolist(),all_agent_path=float(q.mean()),first_follower_path=float(q[:,:,0].mean()),first_follower_peak_mean=float(q[:,:,0].max(1).mean()),n_first_peak_gt_01=int((q[:,:,0].max(1)>.1).sum()),null_lane_control_max=float(q[:,:,-1].max())),first_follower_shape_mae={k:float(v.mean()) for k,v in errors.items()},paired_ci=pairs)
if __name__=='__main__':print(json.dumps(run(),indent=2))
