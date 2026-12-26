"""Matched-filter controls, robust motion and conditional-support diagnostics."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np





def ridge(x,y,r=10.):
    reg=np.eye(x.shape[1])*r;reg[0,0]=0
    return np.linalg.solve(x.T@x+reg,x.T@y)

def history_control(D):
    # Nuisance model: autoregressive heteroscedastic regression vs identity states.
    X,y,f,obs=D
    b=np.zeros_like(y)
    b[:,1:]=np.where(obs[:,:-1],y[:,:-1],0.)
    # causal, deliberately unbounded right-tail indicators for diagnostic slices only
    return np.concatenate([X,b[...,None].clip(-2,2),np.abs(b[...,None]).clip(0,2),
               (b[...,None]*X[...,3:4]).clip(-2,2)],-1)

def controls(D,ar=True,mix=True):
    X,y,f,o=D
    a=history_control(D)[o].astype(float);v=y[o].astype(float)
    if not ar:a[:,6:]=0.
    beta=ridge(a,v)
    err=v-a@beta
    if not mix:return beta,np.repeat(max(np.mean(err**2),1e-5),2),np.array([.5,.5])
    # Two state-independent, zero-mean Gaussian residual scales shared over actors
    # distinguish a heavy-tail explanation from a resource/task explanation.
    vari=np.array([.02,1.]);pi=np.array([.9,.1])
    for _ in range(16):
        ll=-.5*np.log(2*np.pi*vari)-.5*err[:,None]**2/vari+np.log(pi)
        p=np.exp(ll-ll.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        pi=p.mean(0).clip(1e-5);pi/=pi.sum()
        vari=((p.T@(err**2))/p.sum(0).clip(1e-9)).clip(1e-5)
        w=(p/vari).sum(1)
        beta=np.linalg.solve(a.T@(w[:,None]*a)+np.eye(a.shape[1])*1e-3,a.T@(w*v))
        err=v-a@beta
    return beta,vari,pi

def evaluate(data,idx,params,ctrl,sp,out):
    from taskflow.filter15 import extract,infer
    D,scene,slot,groups,sid,ids=extract(data,idx,sp);X,y,f,o=D
    stats={}
    free=np.zeros_like(ids,dtype='f4')
    for tag in ['ar_mix','direct','iid','sticky80','sticky98','ignore_id','carry_same_weights']:
        totals={}
        for start in range(0,len(X),2048):
            sl=slice(start,start+2048)
            d=tuple(q[sl] for q in D)
            xx,yy,ff,oo=d
            if tag=='ar_mix':
                beta,var,pi=ctrl
                mu=history_control(d)@beta
                lp=-.5*np.log(2*np.pi*var)-.5*(yy-mu)[...,None]**2/var+np.log(pi)
                nll=-np.logaddexp(lp[...,0],lp[...,1])
                prior=None
            else:
                name='sticky98' if tag=='carry_same_weights' else tag
                kind='ignore_id' if tag=='carry_same_weights' else tag
                beta,sd=params[name];beta=np.asarray(beta)
                prior,_,nll=infer(d,kind,beta,sd)
                if tag=='ignore_id':free[scene[sl],slot[sl]]=prior[:,10]
                mu=xx[...,:3]@beta[:3]+(1 if tag=='direct' else prior)*(xx[...,3:]@beta[3:])
            m=oo.copy();m[:,:10]=False
            flip=(ff!=np.roll(ff,1,1))&(ff>0)&(np.roll(ff,1,1)>0)
            masks={'all':m,'switch':m&flip,'replacement':m&(groups[sl,None]==2),
                   'moving_front':m&(ff>0)&(xx[...,1]>.05),
                   'typical':m&(abs(yy)<=.6),'tail':m&(abs(yy)>.6)}
            for k,v in masks.items():
                vals=totals.setdefault(k,np.zeros(5))
                vals+=np.array([v.sum(),nll[v].sum(),np.abs(yy-mu)[v].sum(),
                              (np.abs(mu[v])>1).sum(),np.abs(yy)[v].sum()])
            if prior is not None:
                q=prior[:,10][ff[:,10]>0]
                totals.setdefault('priors',np.zeros(5))[:]+=np.array([len(q),q.sum(),(q<.05).sum(),(q>.95).sum(),(q==.5).sum()])
        stats[tag]={}
        for k,(n,*vals) in totals.items():
            keys=['mean','below05','above95','at_half'] if k=='priors' else ['nll','mae','abs_pred_dv_gt_1','abs_dv']
            stats[tag][k]={'n':int(n),**{name:float(v/n) if n else None for name,v in zip(keys,vals)}}
    np.savez_compressed(out/(sp+'.npz'),freeprior=free,sid=sid,ids=ids)
    return stats

def local(cells,group):
    """Scalar conditional action support, opposing endpoints and local residual slope."""
    def pack(sp):
        rows=[v for v in cells[sp][group] if v[4]<.25]
        if not rows:return
        f,x,a,y,_=map(np.asarray,zip(*rows))
        return f,x,np.c_[a,y]
    tr=pack('train')
    if not tr or len(tr[0])<150:return {'status':'insufficient'}
    f,x,t=tr
    def scale(x,tr):return np.c_[np.ones(len(x)),((x-tr.mean(0))/tr.std(0).clip(.01)).clip(-6,6)]
    C=scale(x,x);res=np.empty_like(t)
    for j in range(5):
        m=f!=j
        if not m.any():return {'status':'empty fold'}
        z=scale(x,x[m]);res[~m]=t[~m]-z[~m]@ridge(z[m],t[m])
    coef=ridge(C,t)
    sel=[1,2,4,5,6,7,9,10] # longitudinal/lateral geometry, heading and v,a of ego/focal
    result={}
    global_w=ridge(res[:,:1],res[:,1:],0.0) if np.sum(res[:,0]**2)>1e-6 else np.zeros((1,3))
    for sp in cells:
        if sp=='train':continue
        test=pack(sp)
        if not test:continue
        _,xx,tt=test
        c=scale(xx,x);r=tt-c@coef
        chunks=[]
        for offset in range(0,len(c),64):
            z=c[offset:offset+64,sel]
            dist=(z*z).sum(1)[:,None]+(C[:,sel]**2).sum(1)-2*z@C[:,sel].T
            ids=np.argpartition(dist,127,axis=1)[:,:128]
            a=res[ids,0];y=res[ids,1:];w=(a[...,None]*y).sum(1)/((a*a).sum(1,keepdims=True)+5)
            lo,hi=np.quantile(t[ids,0],[.05,.95],axis=1)
            act=tt[offset:offset+len(z),0]
            # a is endpoint increment. Check actual physical endpoint and +/- 0.1.
            start=xx[offset:offset+len(z),6]
            inside=(act-.1>=lo)&(act+.1<=hi)&(act-.1>=-1)&(act+.1<=1)&(start+act-.1>=-6)&(start+act+.1<=4)
            rad=np.sqrt(np.take_along_axis(dist,ids,1).max(1).clip(0))
            chunks.append(np.c_[w,inside,a.var(1),rad])
        d=np.concatenate(chunks);out={}
        for floor in [.0025,.01,.04]:
            m=(d[:,3]>0)&(d[:,4]>=floor)&(d[:,5]<=3.)
            e=r[m,1:];v=r[m,:1]
            row=dict(n=int(m.sum()),total=len(m))
            if m.any():
                for name,weight in [('local',d[m,:3]),('global',global_w)]:
                    diff=(e-v*weight)**2-e**2
                    row[name]={'delta':diff.mean(0).tolist(),'se':(diff.std(0,ddof=1)/np.sqrt(len(e))).tolist() if len(e)>1 else None}
            out[str(floor)]=row
        result[sp]=out
    return result

def main():
    from taskflow.filter15 import extract
    from taskflow.observable15 import collect
    from taskflow.episodes15 import check_source
    from taskflow.common import dump,manifest_hash
    p=argparse.ArgumentParser()
    for k in ('data','index','latent','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();m=check_source(a.data)
    cohort=json.loads((a.index/'cohort.json').read_text());disc=json.loads((a.latent/'discovery.json').read_text())
    if not (manifest_hash(a.data)==cohort['data_sha']==disc['data_sha'] and disc['index_hash']==cohort['index_hash']):raise ValueError('cohort')
    out=a.out;out.mkdir(exist_ok=False,parents=True)
    D,scene,*_=extract(a.data,a.index,'train')
    rng=np.random.default_rng(17);ix=np.argsort(scene+rng.random(len(scene)))
    _,starts,counts=np.unique(scene[ix],return_index=True,return_counts=True)
    sel=ix[np.arange(len(ix))-np.repeat(starts,counts)<3]
    ctrl=controls(tuple(u[sel] for u in D));del D
    report=dict(data_sha=cohort['data_sha'],index_hash=cohort['index_hash'],ar_mix=[v.tolist() for v in ctrl],
                latent_sha=hashlib.sha256((a.latent/'discovery.json').read_bytes()).hexdigest(),metrics={})
    cells={}
    for sp,parts in m['splits'].items():
        if not parts:continue
        report['metrics'][sp]=evaluate(a.data,a.index,disc['models'],ctrl,sp,out)
        cells[sp]=collect(a.data,a.index,sp)
        print(sp,'complete',flush=True)
    report['support']={k:local(cells,k) for k in ['front','other']}
    dump(out/'diagnostics.json',report)
if __name__=='__main__':main()
