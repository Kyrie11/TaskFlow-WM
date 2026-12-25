"""Rebuild audit tables solely from uploaded aggregate files. Does not recompute scene CIs."""
from pathlib import Path
import sys,zipfile,json,hashlib
import pandas as pd
import numpy as np

def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    audit={};summaries={};pairs={}
    for tag in ['v15_screen','ab15','cd15','ef15']:
        with zipfile.ZipFile(src/(tag+'_summary.zip')) as z:
            s=pd.read_csv(z.open('summary.csv'));p=pd.read_csv(z.open('paired.csv'))
            c=pd.DataFrame([json.load(z.open(k)) for k in z.namelist() if k.endswith('/config.json')])
            assert c[['data_sha','code_sha','index_hash','batch','epochs','updates','seed','splits']].drop_duplicates().shape[0]==1
            meta=json.load(z.open('cohort.json'))
            assert c.iloc[0].data_sha==meta['data_sha'] and c.iloc[0].index_hash==meta['index_hash']
            if tag=='v15_screen':
                baseline=c.iloc[0]
                assert z.getinfo('score.json').file_size==0
                assert json.load(z.open('obs15.json'))==json.loads((src/'obs15.json').read_text())
                assert json.load(z.open('graph.json'))==json.loads('{\n'+(src/'graph15.log').read_text().rsplit('\n{\n',1)[1])
                log=[json.loads(row) for k in z.namelist() if k.endswith('/train.jsonl') for row in z.read(k).splitlines()]
                audit['peak_train_allocated_MB']=max(q['peak_mb'] for q in log)
                audit['epoch_count']=len(log)
                audit['epoch12_best']=sum(json.load(z.open(k))['epoch']==12 for k in z.namelist() if k.endswith('/done.json'))
            for k in ['data_sha','code_sha','index_hash','batch','epochs','updates','seed','splits']:assert c.iloc[0][k]==baseline[k]
            summaries[tag]=s.set_index(['split','arm','seed','group']).sort_index()
            pairs[tag]=p.set_index(['split','contrast','group','metric']).sort_index()
            audit[tag]={'configs':len(c),'rows':len(s),'paired':len(p),'arms':s.arm.nunique()}
    ref=summaries['v15_screen'];p=pairs['v15_screen']
    for name,s in summaries.items():
        pd.testing.assert_frame_equal(s,ref.loc[s.index,s.columns],check_exact=True)
        t=pairs[name]
        pd.testing.assert_frame_equal(t,p.loc[t.index],check_exact=True)
    cal=[]
    for (sp,c,g,k),row in p.iterrows():
        delta=sum(sign*ref.at[(sp,n,17,g),k] for n,sign in zip(c.split(),[1,-1,-1,1]))
        cal.append(abs(delta-row.delta))
    audit['max_abs_difference']=max(cal)
    assert max(cal)<1e-10
    with zipfile.ZipFile(src/'v15_confirm.zip') as z:
        logs=[k for k in z.namelist() if k.endswith('.log')]
        audit['confirm_failed']=sum(b'ValueError: Wrong cohort' in z.read(k) for k in logs)
        assert audit['confirm_failed']==len(logs)==27
    with zipfile.ZipFile(src/'TaskFlow-WM.zip') as z:
        assert hashlib.sha256(b''.join(z.read(k) for k in sorted(z.namelist()) if k.startswith('taskflow/') and k.endswith('.py'))).hexdigest()==baseline.code_sha
    ref.reset_index().to_csv(out/'screen.csv',index=False)
    z=p.reset_index()
    z[z.metric.isin(['ade','energy','speed'])].to_csv(out/'contrasts.csv',index=False)
    (out/'audit.json').write_text(json.dumps(audit,indent=2));print(audit)
if __name__=='__main__':main(Path(sys.argv[1]),Path(__file__).resolve().parent/'out')
