"""CPU regression checks, no logs, checkpoints, GPU or torch required."""
import tempfile,os,sys,subprocess,zipfile,json
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
def main():
    with tempfile.TemporaryDirectory() as path:
        os.environ['TF_HOME']=path
        from tf26.config import OUT,code,SEEDS
        from tf26.audit import mixture,posterior
        from tf26.report import summarize,MET
        assert code(25)=='c685df7269dcf0720c0ded995c4084d2865e141fd7345e852d2ccbe9793fd7a9'
        u,nll=posterior(np.array([0.,20.]),np.array([.05,.8]),.05)
        assert np.isfinite(nll).all() and u[0]<.05 and u[1]>.99
        fit=mixture(np.ones((10,1)),np.arange(10)/10)
        assert np.isfinite(fit[1]).all()
        dirs={}
        for a in ('strong','offset'):
            for seed in SEEDS:
                d=OUT/'val'/f'{a}_{seed}'
                d.mkdir(parents=True)
                dirs['val',a,seed]=d
                from tf26.config import trials
                for t in trials(a,'val'):
                    df=pd.DataFrame([dict(group='all',key=str(k),actors=1,**{m:float(a=='offset') for m in MET}) for k in range(6)])
                    df.to_csv(d/(t+'.csv.gz'),index=False)
        summarize(dirs,OUT)
        p=pd.read_csv(OUT/'paired.csv.gz')
        assert (p[p.contrast=='offset strong']['mean']==1).all() and len(p)>0
        dirs.pop(('val','offset',43))
        summarize(dirs,OUT)
        assert 'offset strong' not in set(pd.read_csv(OUT/'paired.csv.gz').contrast)
        def call(*args,rc=0):
            ret=subprocess.run([sys.executable,*map(str,args)],cwd=root,capture_output=True,text=True)
            assert ret.returncode==rc,(ret.stdout,ret.stderr)
        call('scripts/flow26.py','pack',rc=1)
        m=json.loads((OUT/'latest.json').read_text())
        assert m['partial'] and m['complete']==0 and len(m['missing'])==45
        with zipfile.ZipFile(Path(m['folder'])/m['reports'][0]['name']) as z:assert z.testzip() is None
        call('scripts/report15.py','--base',OUT/'empty',rc=2)
        call('scripts/graph_report.py','--candidates',OUT/'absent','--labels',OUT/'none','--out',OUT/'status.json')
        assert json.loads((OUT/'status.json').read_text())['status']=='unscored'
        for k in ['data','runs']:
            (OUT.parent.parent/'old'/k).mkdir(parents=True)
            (OUT.parent.parent/'old'/k/'item').write_text('unchanged')
        call('scripts/storage16.py','--old',Path(path)/'old','--new',Path(path)/'new','--apply')
        call('scripts/storage16.py','--old',Path(path)/'old','--new',Path(path)/'new','--apply')
        assert (Path(path)/'old/runs').samefile(Path(path)/'new/runs')
        assert (Path(path)/'new/data/item').read_text()=='unchanged'
    print('PASS')
if __name__=='__main__':main()
