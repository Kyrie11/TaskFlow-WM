"""Average identical-seed panels within scene, bootstrap independent scenes."""
from pathlib import Path
import numpy as np,pandas as pd,sys
from tf20.report import boot
def summarize(root):
    out=[]
    def compare(df,g,keys,metrics,pairs,arm):
        if df.empty:return
        for metric in metrics:
            pivot=df.pivot(index=['seed','key',*keys],columns='path',values=metric)
            for name,coef in pairs.items():
                v=sum(pivot[k]*x for k,x in coef.items()).dropna()
                if not len(v):continue
                avg=v.groupby(level=['key','seed']).mean().unstack()
                if avg.isna().any().any():raise ValueError('unmatched seeds')
                d=avg.mean(axis=1).values
                out.append([arm,g,metric,name,len(d),len(v),d.mean(),*boot(d),np.median(d),int((d<0).sum()),' '.join(str(i) for i in avg.columns),' '.join(map(str,avg.mean(0)))])
    if (root/'focal20.csv').exists():
        t=pd.read_csv(root/'focal20.csv',dtype={'key':str},keep_default_na=False,na_values=['','nan'])
        for (a,ck),r in t.groupby(['arm','checkpoint']):
            pairs={m+'-'+n:{m:1,n:-1} for m,n in [('true','pin'),('online','pin'),('null','pin'),('wrong','null'),('true','wrong'),('true','null'),('clock','online'),('true','clock'),('true','early'),('true','late'),('true','online')]}
            pairs['release-minus-new']={'null':2,'pin':-1,'true':-1}
            pairs['clock-minus-identity']={'clock':2,'online':-1,'true':-1}
            for group,v in [('early',r[r.tick<=10]),('mobile',r[r.mobile==1]),('both_early',r[(r.tick<=10)&(r.both==1)])]:
                if group=='both_early':
                    v=v[v.groupby(['key','slot']).seed.transform('nunique')==r.seed.nunique()]
                compare(v,group,['slot'],['ade'] if group=='mobile' else ['ade','post1','post2'],pairs,a+'_'+ck)
    if (root/'curvature20.csv').exists():
        t=pd.read_csv(root/'curvature20.csv',dtype={'key':str},keep_default_na=False,na_values=['','nan'])
        for (g,ck),r in t.groupby(['group','checkpoint']):
            compare(r,g,[],['ade','lat5','lat10','lat15','lat20'],{'total':{'CC':1,'MM':-1},'curvature':{'MC':.5,'MM':-.5,'CC':.5,'CM':-.5},'acceleration':{'CM':.5,'MM':-.5,'CC':.5,'MC':-.5}},ck)
    if out:pd.DataFrame(out,columns='arm group metric contrast scenes rows delta lo hi median better seeds per_seed'.split()).to_csv(root/'factor_summary.csv',index=False)
if __name__=='__main__':summarize(Path(sys.argv[1]))
