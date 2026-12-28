"""Check report code on existing measured V22 scene deltas and focal interventions only.
Test tables are temporary plumbing fixtures. They are not V23 model results."""
from pathlib import Path
import tempfile,pandas as pd,numpy as np,sys
from tf23 import report
from tf23.config import *
def run(root):
    p=root/'matched/jobs/main'
    assert read(p/'base-off_17/config.json')['code_sha']==code(22)
    v=pd.read_csv(root/'focal/focal_scene22.csv.gz',keep_default_na=False,na_values=['','nan'])
    assert v.shape[0]==17421
    x=v[v.group=='legacy'].pivot(index=['seed','key','slot'],columns=['arm','path'],values='ade')
    def diff(a):return x[a,'true']-x[a,'null']
    d=(diff('prior-maint')-diff('prior-off')).groupby(['seed','key']).mean().unstack(0)
    assert abs(d.values.mean()+.0115182)<1.e-7
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);dirs={}
        # Real risk data exercise the summary and CI paths; remap columns only in this test.
        for seed in SEEDS:
            s=pd.read_csv(p/f'risk_{seed}/risk_scene.csv')
            for arm,label in [('base','base-off'),('copy','base-copy')]:
                dest=out/f'{arm}_{seed}';dest.mkdir();dirs[arm,seed]=dest
                t=s[(s.arm==label)&(s.group=='all')].copy()
                t['actors']=t.groupby('key').key.transform('size')
                t['ade']=t.cost_mae;t['energy']=t.gap_mae
                t.to_csv(dest/'normal.csv.gz',index=False)
        old=report.TESTS;report.TESTS={}
        try:report.summarize(out,dirs,expected_actors=459)
        finally:report.TESTS=old
        z=pd.read_csv(out/'paired.csv');d=z.query("metric=='ade'").iloc[0]
        expected=pd.read_csv(p/'risk22.csv').query("group=='all' and metric=='cost_mae' and arm=='base-copy' and ref=='base-off'").iloc[0].delta
        assert np.isclose(d.delta,-expected) and d.scenes==459
        assert len(pd.read_csv(out/'guard.csv'))==1
    print('OK: source, focal, three-seed paired summary, guard and missing-arm handling')
if __name__=='__main__':run(Path(sys.argv[1]))
