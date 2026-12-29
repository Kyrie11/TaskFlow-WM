"""CPU recheck using original V23 jobs and unpacked R24 scenes. No model weights."""
import sys,json,tempfile
import numpy as np,pandas as pd
from pathlib import Path
import tf24.report as report
import tf23.report as old
from tf22.common import code
from tf24.config import ARMS,SEEDS,trials
def run(base,hist,out):
    report.PREV=hist/'jobs'
    r=base/'round24';folder=r/'report';out.mkdir(exist_ok=True,parents=True)
    meta=json.loads((folder/'bundle.json').read_text())
    assert not meta['partial'] and meta['code']==code(24)
    dirs={(a,s):r/'jobs'/f'{a}_{s}' for a in ARMS for s in SEEDS}
    for (a,s),d in dirs.items():
        j=json.loads((d/'done.json').read_text());assert (j['arm'],j['seed'],j['code'],j['smoke'])==(a,s,code(24),False)
        assert all((d/(t+'.csv.gz')).is_file() for t in trials(a))
    def read(d,name):
        f=d/(name+'.csv')
        return pd.read_csv(f if f.exists() else str(f)+'.gz')
    print('V24 valid jobs',len(dirs),'scene tables',sum(len(trials(a)) for a,s in dirs),flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        report.summarize(dirs,p)
        for name in ['paired','summary','guard','grad']:
            a,b=read(folder,name),read(p,name)
            pd.testing.assert_frame_equal(a,b,rtol=1e-7,atol=1e-10,check_dtype=False)
            print('R24',name,len(a),'verified',flush=True)
        jobs={(a,s):hist/'jobs'/f'{a}_{s}' for a in old.ARMS for s in SEEDS}
        jobs['focal',29]=base/'round23/jobs/focal_29'
        old.summarize(p,jobs)
        a,b=read(hist,'paired'),read(p,'paired')
        a,b=[v[v.contrast.str.startswith('focal ')] for v in (a,b)]
        assert len(a)==96
        pd.testing.assert_frame_equal(a,b,rtol=1e-6,atol=1e-9,check_dtype=False)
        print('R23 includes recovered focal_29',len(a),'verified',flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
