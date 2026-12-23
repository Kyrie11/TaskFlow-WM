"""Independent 1D car-following toy truth. Not a WOMD benchmark."""
import argparse
import numpy as np

def integrate(x,u,dt=.1):
    y=x.copy(); a=.5*(x[:,4]+u[:,0]); v=np.maximum(x[:,3]+a*dt,0)
    direction=np.stack((np.cos(x[:,2]),np.sin(x[:,2])),-1)
    y[:,:2]+=direction*(.5*(x[:,3]+v)*dt)[:,None]
    y[:,3]=v;y[:,4:]=u;return y

def decisions(x,active,ego_target,noise):
    n=len(x); u=np.zeros((n,2),np.float32)
    for i in range(n):
        if not active[i]:continue
        if i==0:a=ego_target
        else:
            d=x[:,0]-x[i,0]
            same=np.abs(x[:,1]-x[i,1])<1.
            front=np.where(active&same&(d>0),d,1e4).argmin()
            a=.65*(14-x[i,3])
            if active[front] and same[front] and d[front]>0 and d[front]<65:
                gap=d[front]-4.5
                a=min(a,.5*(gap-3-1.2*x[i,3])+.8*(x[front,3]-x[i,3]))
            a+=noise[i]
        u[i,0]=np.clip(a,max(-6,x[i,4]-1),min(4,x[i,4]+1))
    return u

def item(seed,n=8,m=64,k=8):
    rng=np.random.default_rng(seed);x=np.zeros((91,n,6),np.float32)
    active=np.arange(n)<min(5,n); size=np.zeros((n,2),np.float32);size[active]=[4.5,1.8]
    ids=np.where(active,np.arange(n)+100,-1).astype(np.int64)
    # ego ahead of two following agents, plus one parallel vehicle
    x[0,:min(n,5),0]=np.array([0,-22,-45,25,-8])[:min(n,5)]+rng.normal(0,1,min(n,5))
    if n>=5:x[0,4,1]=3.7
    x[0,active,3]=rng.uniform(10,14,active.sum())
    noise=rng.normal(0,.15,(90,n))
    ego=rng.uniform(-2.5,2.5,9).repeat(10)
    for t in range(90):
        x[t+1]=integrate(x[t],decisions(x[t],active,ego[t],noise[t]))
    origin=x[10,0,:2].copy(); x[...,0:2]-=origin; x[:,~active]=0
    lanes=np.zeros((m,4),np.float32);lane_ids=np.full(m,-1,np.int64);lm=np.zeros(m,bool)
    for j in range(m):
        lane=j%2; idx=j//2; x0=-100+idx*8
        lanes[j]=[x0,3.7*lane,x0+8,3.7*lane];lane_ids[j]=lane+1;lm[j]=True
    return dict(x=x,valid=np.broadcast_to(active,(91,n)).copy(),size=size,ids=ids,lanes=lanes,lane_ids=lane_ids,
                lane_mask=lm,conflicts=np.zeros((k,2),np.float32),conflict_mask=np.zeros(k,bool),
                sid=np.array(f'toy-{seed}'),layout=np.array('corridor'))

def paired(item,h,seed,alternative):
    rng=np.random.default_rng(seed); noise=rng.normal(0,.15,(h,len(item['ids'])))
    z0=item['x'][10].copy();active=item['valid'][10]
    ego=np.zeros((2,h,2),np.float32); outputs=[]; controls=[]
    for mode in range(3): # N, F, Z
        x=z0.copy();ys=[];us=[]
        for t in range(h):
            u=decisions(x,active,0. if mode==0 else (alternative if np.isscalar(alternative) else alternative[t]),noise[t])
            if mode==2:u[1:]=controls[0][t,1:]
            x=integrate(x,u);ys.append(x);us.append(u)
        outputs.append(np.stack(ys)); controls.append(np.stack(us))
    ego[0]=controls[0][:,0];ego[1]=controls[1][:,0]
    return np.stack(outputs),ego

def main():
    from .data import Writer
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--train',type=int,default=128)
    p.add_argument('--val',type=int,default=32);p.add_argument('--test',type=int,default=64);p.add_argument('--seed',type=int,default=17)
    a=p.parse_args();w=Writer(a.out,32)
    for s,num,off in [('train',a.train,0),('val',a.val,100000),('test_id',a.test,200000)]:
        for i in range(num):w.add(s,item(a.seed+off+i))
    w.close({'dataset':'synthetic-toy','dt':.1,'anchor':10,'config':vars(a)})
if __name__=='__main__':main()
