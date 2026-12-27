"""Pair focal interventions over ALL 3 frozen V20 seeds after completed replication."""
import os,json
from pathlib import Path
from tf20 import factor
from .aggregate import summarize
import pandas as pd,torch

@torch.no_grad()
def run():
    root=Path(os.environ['TF_HOME'])/'runs'
    src=root/'round20/matched/jobs/main'
    dst=root/'round21/replication'
    factor.HASHES={factor.sha('tf20')}
    rows=[]
    for arm in ('prior-off','prior-maint','rule-off','rule-maint'):
        for seed in (17,29,43):
            folder=(src if seed==17 and arm!='rule-maint' else dst/'matched/jobs/rep')/(arm+'_'+str(seed))
            assert json.loads((folder/'config.json').read_text())['seed']==seed
            factor.focal(folder,rows,'best')
    t=pd.DataFrame(rows,columns='seed arm checkpoint epoch key slot path ade post1 post2 tick both mobile'.split())
    assert (t.groupby(['key','slot','path']).size()==12).all()
    t.to_csv(dst/'focal20.csv',index=False)
    summarize(dst)
if __name__=='__main__':run()
