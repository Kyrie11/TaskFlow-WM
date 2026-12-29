"""Independent CPU audits. No training data, raw motion or scenario identifiers are exported."""
import sys,os,fcntl,random,time,json
import numpy as np,pandas as pd
from .config import *
from tf20.report import boot

def ci(a):
    v=np.asarray(a,float)
    if not len(v):return [0,np.nan,np.nan,np.nan]
    return [len(v),v.mean(),*boot(v)]

def support(out):
    """One-dimensional log projection. Both endpoints need empirical and physical coverage."""
    from tf22.support import collect,fit
    train,val=collect('train'),collect('val')
    X=train[:,7:]
    V=val[:,7:]
    Y=train[:,4:7]
    r=np.zeros_like(Y)
    for i in range(5):
        m=train[:,0]==i
        assert m.any()
        r[m]=Y[m]-X[m]@fit(X[~m],Y[~m])
    res=val[:,4:7]-V@fit(X,Y)
    scale=np.maximum(X.std(0),.1)
    # Local neighborhoods, same context coordinates and no future actor motion in support.
    rows=[]
    for tight in [0,1]:
        sel=train[:,2]==tight
        ids=np.flatnonzero(val[:,2]==tight)
        if sel.sum()<64 or not len(ids):
            rows.append(dict(tight=tight,ntrain=sel.sum(),total=len(ids),status='insufficient'))
            continue
        def basis(z):
            return np.stack([np.ones(len(z)),z[:,7].clip(0,2),z[:,6].clip(-2,2)],1)
        stats=[]
        for i in ids:
            dist=np.linalg.norm((X[sel]-V[i])/scale,axis=1)
            j=np.argpartition(dist,63)[:64]
            lo,hi=np.quantile(train[sel,4][j],[.05,.95])
            ae=V[i,4]*5
            lo=max(lo,ae-1,-6)
            hi=min(hi,ae+1,4)
            a=val[i,4]
            stats.append([a-.1>=lo and a+.1<=hi and np.var(r[sel,0][j])>=.01,dist[j].max()])
        ok,radius=np.asarray(stats).T
        for cap in [3.,6.]:
            keep=ids[(ok>0)&(radius<=cap)]
            for n in [1,3]:
                for k,tag in [(1,'same_tick'),(2,'next_half_second')]:
                    design=r[sel,:1]*basis(X[sel])[:,:n]
                    beta=fit(design,r[sel,k])
                    slope=basis(V[keep])[:,:n]@beta
                    e=res[keep,k]
                    gain=(e-res[keep,0]*slope)**2-e**2
                    z=pd.Series(gain,index=val[keep,1]).groupby(level=0).mean()
                    number,mean,lo,hi=ci(z)
                    rows.append(dict(tight=tight,radius=cap,features=n,target=tag,ntrain=sel.sum(),total=len(ids),
                        supported=len(keep),scenes=number,delta_mse=mean,lo=lo,hi=hi,slope=slope.mean() if number else None,
                        clipped=val[keep,3].mean() if number else None,status='diagnostic' if number else 'unsupported'))
    pd.DataFrame(rows).to_csv(out/'support.csv',index=False)

def streams(split):
    from taskflow.data import Scenes
    ds=Scenes(D,split)
    with np.load(INDEX/(split+'.npz'),allow_pickle=False) as z:
        series,ids,sid=z['series'],z['ids'],z['sid']
    assert len(ds)==len(sid)
    for i,b in enumerate(ds):
        assert sid[i]==b['sid'] and np.array_equal(ids[i],b['ids'])
        x=b['x'][:31].astype(float)
        v=x[...,3]
        m=b['valid'][:31]
        for t in range(4,30):
            f=series[i,t]
            actors=np.flatnonzero((f>0)&m[t-4:t+2].all(0)&(np.arange(len(f))>0))
            if not len(actors):continue
            j=f[actors]-1
            own=x[t,actors]
            h=own[:,2]
            rel=x[t,j,:2]-own[:,:2]
            gap=rel[:,0]*np.cos(h)+rel[:,1]*np.sin(h)-.5*(b['size'][actors,0]+b['size'][j,0])
            dv=v[t,j]*np.cos(x[t,j,2]-h)-own[:,3]
            u=np.stack([np.ones(len(j)),own[:,3]/20,own[:,4]/5,
                v[t,actors]-v[t-1,actors],v[t-1,actors]-v[t-2,actors],
                (v[t,actors]-v[t-4,actors])/2,gap/30,dv/10,np.minimum(gap-2-1.2*own[:,3],0)/10],1)
            yield i,t,actors,f[actors],u.clip(-4,4),v[t+1,actors]-v[t,actors]

def mixture(x,y):
    def fit(w):return np.linalg.solve(x.T@(w[:,None]*x)+np.eye(x.shape[1]),x.T@(w*y))
    coef=fit(np.ones(len(y)))
    pi=.1
    s=np.array([.12,1.])
    for _ in range(12):
        err=y-x@coef
        pr=posterior(err,s,pi)[0]
        w=np.stack([1-pr,pr],1)
        pi=pr.mean().clip(.01,.49)
        s=np.sqrt((w.T@err**2)/np.maximum(w.sum(0),1)).clip(.015,10)
        coef=fit(w@(1/s**2))
    return coef,s,pi

def posterior(err,s,p):
    ll=-.5*(err[:,None]/s)**2-np.log(s)-.5*np.log(2*np.pi)
    u=ll[:,0]+np.log1p(-p)
    v=ll[:,1]+np.log(p)
    ll=np.logaddexp(u,v)
    return np.exp(v-ll),-ll

def discovery(out):
    # A negative control for apparent episodes: a slow state changes variance only.
    X=[];Y=[]
    for i,t,a,f,x,y in streams('train'):
        if t>=10:
            X.append(x);Y.append(y)
    coef,s,pi=mixture(np.concatenate(X),np.concatenate(Y))
    dump(out/'fit.json',dict(coef=coef.tolist(),sigma=s.tolist(),prior=float(pi),rows=sum(map(len,Y))))
    del X,Y
    rows=[]
    for sp in ['val','test_id','test_ood']:
        last={}
        data=[]
        for i,t,actors,f,x,y in streams(sp):
            residual=y-x@coef
            for k,j in enumerate(actors):
                prev,old,post=last.get((i,j),(-2,-1,np.full(4,pi)))
                linked=t==prev+1
                same=linked and f[k]==old
                w=np.array([0.,.8*linked,.8*same,.8*linked*(t%5!=0)])
                prior=pi+w*(post-pi)
                updated,nll=posterior(np.full(4,residual[k]),s,prior)
                last[i,j]=t,f[k],updated
                if t>=10:data.append([i,('same' if same else 'change' if linked else 'entry'),*nll,*prior])
            if len(last)>4096:last={k:v for k,v in last.items() if k[0]==i}
        cols=['iid','carry','episode','clock']
        z=pd.DataFrame(data,columns=['scene','type',*cols,*['p_'+c for c in cols]])
        for k in ['all','same','entry','change']:
            group=z if k=='all' else z[z.type==k]
            v=group.groupby('scene').mean(numeric_only=True)
            for a,b in [('carry','iid'),('episode','iid'),('episode','carry'),('episode','clock')]:
                rows.append([sp,k,a,b,len(group),*ci(v[a]-v[b]),v[a].mean(),v['p_'+a].mean()])
    pd.DataFrame(rows,columns='split group model ref steps scenes delta_nll lo hi nll prior_high'.split()).to_csv(out/'filter.csv',index=False)

def conflict(out):
    from waymo_open_dataset.protos import scenario_pb2
    from taskflow.prepare import records
    from taskflow.geometry_v13 import Registry
    from tf20.geometry import crossing,rank
    from tf20.zones import extra
    from tf21.footprint import support
    raw=Path(os.getenv('WOMD_ROOT','/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario'))
    files=sorted(f for f in raw.rglob('*') if f.is_file() and ('tfrecord' in f.name or '.record' in f.name) and
        ('training' in f.name or 'training' in f.parts) and all(t not in str(f) for t in ('training_20s','interactive','validation')))
    random.Random(17).shuffle(files)
    limit=int(os.getenv('RECORDS','12000'))
    skip=int(os.getenv('SKIP','4000'))
    assert limit>0 and skip>=0
    def trace(t):
        if len(t.states)!=91 or not all(v.valid and v.HasField('center_z') for v in t.states[10:]):return
        q=np.array([[r.center_x,r.center_y,r.center_z,r.heading,r.length,r.width,r.height] for r in t.states[10:]])
        if np.isfinite(q).all() and (q[:,4:]>0).all() and np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()>=5:return q
    def speed(t):
        a,b=t.states[8],t.states[10]
        return np.hypot(b.center_x-a.center_x,b.center_y-a.center_y)/.2 if a.valid else 0.
    seen=set()
    rows=[]
    count=0
    totals={'usable_ego':0,'pairs':0}
    for f in files:
        for data in records(f):
            count+=1
            if count<=skip:continue
            s=scenario_pb2.Scenario()
            s.ParseFromString(data)
            if s.scenario_id in seen:raise ValueError('Duplicate scenario')
            seen.add(s.scenario_id)
            if len(seen)%500==0:print('raw',len(seen),flush=True)
            if s.current_time_index==10 and len(s.timestamps_seconds)==91 and np.allclose(np.diff(s.timestamps_seconds),.1,atol=.002) and 0<=s.sdc_track_index<len(s.tracks):
                ego=s.tracks[s.sdc_track_index]
                e=trace(ego)
                if e is not None:
                    totals['usable_ego']+=1
                    reg=None
                    for j,t in enumerate(s.tracks):
                        if j==s.sdc_track_index or t.object_type!=1:continue
                        z=trace(t)
                        if z is None or np.linalg.norm(z[0,:2]-e[0,:2])>80:continue
                        totals['pairs']+=1
                        hit=crossing(np.stack([e[:,:3],z[:,:3]],1),np.ones((81,2),bool))
                        if hit is None:
                            # Deterministic 5% burden sample, no future-based ranking.
                            if int(hashlib.sha256(f'{s.scenario_id}/{t.id}'.encode()).hexdigest()[:8],16)%20:continue
                            group='background'
                        else:group='height' if hit[3]>4 else 'ambiguous' if hit[3]>=2 else 'near' if hit[1]<=2 else 'far'
                        if reg is None:reg=Registry.scenario(s)
                        pose=np.array([e[0],z[0]])
                        P,Q=[reg.expand_distance(reg.starts(q[[0,1,3]],top=3),limit=65,max_paths=256)[0] for q in pose]
                        candidates=reg.candidates(P,Q)
                        for method,items in [('map',candidates),('heading',extra(reg,pose,P,Q,candidates))]:
                            pts=list(items.values())[:8]
                            top8=bool(hit and 1<=rank(items,hit[0])<=8)
                            footprint,close,sync,_,_,_=support(e,z,pts)
                            # Prefix-only CV order of top proposal against observed crossing order.
                            role=good=np.nan
                            if group in ('near','far'):
                                _,_,_,_,_,offset=support(e,z,[{'point':hit[0]}])
                                ve,vz=speed(ego),speed(t)
                                if np.isfinite(offset) and abs(offset)>.1:
                                    role=0.
                                    if pts and min(ve,vz)>1 and np.linalg.norm(pts[0]['point']-hit[0])<=3:
                                        delta=pts[0]['ego_s']/ve-pts[0]['actor_s']/vz
                                        role=float(abs(delta)>.1)
                                        if role:good=float(offset*delta>0)
                            rows.append([len(seen),group,method,len(pts)>0,top8,footprint,close,sync,role,good])
                    if reg is not None:reg.intersections.cache_clear()
            if len(seen)>=limit:break
        if len(seen)>=limit:break
    if len(seen)<limit or not rows:raise RuntimeError(f'Raw training records insufficient: {len(seen)}/{limit}, check WOMD_ROOT and SKIP')
    z=pd.DataFrame(rows,columns='scene group method proposed hit8 footprint within2 sync role_coverage order_agree'.split())
    result=[]
    for (g,m),block in z.groupby(['group','method']):
        for metric in z.columns[3:]:
            if metric=='hit8' and g=='background':continue
            v=block.groupby('scene')[metric].mean().dropna()
            result.append([g,m,metric,len(block),block[metric].count(),*ci(v)])
    pd.DataFrame(result,columns='group method metric pairs graded scenes mean lo hi'.split()).to_csv(out/'geometry.csv',index=False)
    dump(out/'counts.json',dict(**totals,records=len(seen),skip=skip,files=len(files)))

def main(name):
    out=OUT/name
    out.mkdir(exist_ok=True,parents=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tmp=out/str(time.time_ns())
        tmp.mkdir()
        if name!='conflict':
            from scripts.flow22 import validate
            validate(D,INDEX,'matched')
        {'discovery':discovery,'support':support,'conflict':conflict}[name](tmp)
        files={p.name:digest(p) for p in tmp.iterdir()}
        for k in files:(tmp/k).replace(out/k)
        tmp.rmdir()
        dump(out/'done.json',dict(code=code(26),files=files))
        print(name,'complete',out,flush=True)
if __name__=='__main__':main(sys.argv[1])
