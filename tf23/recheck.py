"""Paired checks, no model/data dependencies. Input is the extracted round22 folder."""
from pathlib import Path
import numpy as np,pandas as pd
def run(root,out):
    rng=np.random.default_rng(23013)
    rows=[]
    def stats(name,g,m,d):
        x=np.sort(np.asarray(d.dropna(),float)*1000)
        n=len(x)
        assert n and np.isfinite(x).all()
        lo,hi=np.quantile(rng.choice(x,size=(20000,n)).mean(1),[.025,.975])
        # MC symmetric-null check complementary to the percentile bootstrap
        p=None
        if n<=150:
            tot=sum((abs((x*rng.choice([-1,1],(2000,n))).mean(1))>=abs(x.mean())-1.e-10).sum() for _ in range(50))
            p=(tot+1)/100001
        rows.append([name,g,m,n,(x<0).sum(),(x==0).sum(),x.mean(),lo,hi,np.median(x),x[1:].mean(),x[3:].mean(),p])
    s=pd.read_csv(root/'focal/focal_scene22.csv.gz',keep_default_na=False,na_values=['','nan'])
    for g,z in s.groupby('group'):
        assert z.seed.nunique()==3
        for m in ['ade','post1','post2']:
            w=z.pivot(index=['key','slot','seed'],columns=['arm','path'],values=m)
            def effect(a,x,y):return w[a,x]-w[a,y]
            def emit(n,d):
                t=d.dropna().groupby(level=['key','seed']).mean().unstack()
                assert t.shape[1]==3 and not t.isna().any().any()
                stats(n,g,m,t.mean(1))
            if g=='legacy':
                for y in ['null','wrong','online']:
                    vals={}
                    for a in ['prior','rule']:
                        vals[a]=effect(a+'-maint','true',y)-effect(a+'-off','true',y)
                        emit(a+' interaction '+y,vals[a])
                    emit('prior minus rule interaction '+y,vals['prior']-vals['rule'])
            else:
                for x,y in [('true','online'),('true','clock'),('clock','online'),('true','late'),('true','early'),('null','pin'),('true','null')]:
                    if y=='null' and g.startswith('open'):continue
                    emit(x+' - '+y,effect('dual-maint',x,y))
    path=root/'matched/jobs/main'
    s=pd.read_csv(path/'cluster.csv.gz')
    for (g,m),z in s[s.group.isin(['all','moving_change','contest_early','front'])].groupby(['group','metric']):
        if m not in ('ade','energy','energy50','energy75','lateral_abs20'):continue
        w=z.pivot(index='key',columns='contrast',values='delta')
        for a,b in [('off','copy'),('yaw','copy'),('core','copy'),('noyaw','copy'),('off','yaw')]:
            stats(a+' - '+b,g,m,w['base-'+a+' direct-off']-w['base-'+b+' direct-off'])
        if m in ('ade','energy'):
            stats('newonly - dual',g,m,w['dual-maint@dual-newonly dual-maint'])
            stats('newonly - refresh',g,m,w['dual-maint@dual-newonly dual-maint']+w['dual-maint refresh-maint'])
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows,columns='effect group metric n better ties mean lo hi median omit_best1 omit_best3 symmetry_p'.split()).to_csv(out/'sensitivity.csv',index=False)
    t=pd.read_csv(path/'summary.csv')
    a=t[t.group=='all'].pivot(index='seed',columns='arm',values=['ade','energy','energy50'])
    r=[]
    for m in ['ade','energy','energy50']:
        for y in ['base-copy','direct-off']:
            for x in ['base-off','base-core','base-yaw','base-noyaw','base-copy']:
                r.append([x,y,m,*((a[m,x]-a[m,y])*1000)])
    pd.DataFrame(r,columns=['arm','ref','metric',*a.index]).to_csv(out/'seeds.csv',index=False)
if __name__=='__main__':
    import sys
    run(*map(Path,sys.argv[1:]))
