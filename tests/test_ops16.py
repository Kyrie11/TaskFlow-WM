"""I/O and arithmetic tests, no simulated driving evidence."""
import sys,tempfile,json,subprocess,unittest,zipfile,os,hashlib
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tf16.report import report
from tf16.extra import permuted
from tf16.pathcheck import observed
from scripts.flow16 import validate,code,CODE

class Ops(unittest.TestCase):
    def test_code(self):self.assertEqual(code(True),CODE)
    def test_permute(self):
        z=dict(target=np.array([[0,1,2,-1]]),anchor=np.ones((1,4)),speed=np.ones((1,4)),
               candidates=np.tile([1,2,0,0],(1,4,1)))
        p=permuted(z)
        self.assertEqual(sorted(p.ravel()),[-1,0,1,2])
    def test_math(self):
        x=np.array([[[0,1],[1,0]],[[2,1],[1,2]]],float)
        v=np.ones((2,2),bool)
        pt,lag=observed(x,v);np.testing.assert_allclose(pt,[1,1]);self.assertEqual(lag,0)
        v[0,0]=False;self.assertIsNone(observed(x,v))
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            plan=['base-off_17','oracle-off_17','oracle-off_29']
            report(root,plan)
            for i,tag in enumerate(plan[:2]):
                p=root/tag;p.mkdir();r=tag.split('-')[0]
                (p/'config.json').write_text(json.dumps(dict(ref=r,surface='off',seed=17,splits='val')))
                (p/'done.json').write_text(json.dumps(dict(trials=[[r,'off']])))
                (p/f'val__{r}-off.csv').write_text('key,group,actors,labeled,ade,energy\na,all,2,1,'+str(i)+',2\nb,all,4,3,1,0\n')
            report(root,plan);t=pd.read_csv(root/'paired.csv')
            self.assertEqual(t.loc[t.metric=='ade','delta'].item(),.5)
            self.assertTrue(json.loads((root/'status.json').read_text())['partial'])
    def test_archives(self):
        with tempfile.TemporaryDirectory() as d:
            env=dict(os.environ,TF_HOME=d)
            def run(*args):
                return subprocess.check_output([sys.executable,'scripts/flow16.py',*args],env=env)
            self.assertEqual(len(run('plan','confirm15').splitlines()),28)
            run('labels')
            o=Path(d)/'runs/round16'
            self.assertEqual(json.loads((o/'score.json').read_text())['status'],'unscored')
            (o/'raw.csv').touch();(o/'best.pt').touch();(o/'test.npz').touch()
            run('pack')
            with zipfile.ZipFile(o.parent/'TaskFlow-WM-R16-upload.zip') as z:
                self.assertFalse(any(f.endswith(('.pt','.npz','raw.csv')) for f in z.namelist()))
    def test_diagnostics(self):
        from tf16.diagnose import controls,local
        rng=np.random.default_rng(17)
        x=rng.normal(size=(20,30,6));x[:,:,0]=1
        y=rng.normal(size=(20,30));d=x,y,np.ones_like(y),np.ones_like(y,dtype=bool)
        b,var,pi=controls(d)
        self.assertTrue(np.isfinite(b).all() and (var>0).all())
        self.assertAlmostEqual(pi.sum(),1.)
        z=[(i%5,rng.normal(size=23)*.1,rng.uniform(-.4,.4),rng.normal(size=3),0.) for i in range(300)]
        results=local({'train':{'g':z[:200]},'val':{'g':z[200:]}},'g')
        self.assertEqual(results['val']['0.01']['total'],100)

    def test_match(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);idx=root/'idx';idx.mkdir()
            for key in ('sid','ids','valid','x','lane_s','conflict_lane_ids'):np.save(root/(key+'.npy'),np.array([1,2]))
            np.savez(idx/'val.npz',sid=[1,2],ids=[1,2])
            m=dict(dataset='WOMD Scenario',config=dict(map_policy='agent',holdout_layout='junction'),splits={'val':[dict(path='.',n=2)]})
            (root/'manifest.json').write_text(json.dumps(m))
            meta=dict(data_sha=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),index_hash=hashlib.sha256(hashlib.sha256((idx/'val.npz').read_bytes()).digest()).hexdigest(),source='post_window_proxy')
            (idx/'cohort.json').write_text(json.dumps(meta))
            validate(root,idx,'matched')
            np.save(root/'ids.npy',np.array([2,1]))
            with self.assertRaises(ValueError):validate(root,idx,'matched')
            (root/'manifest.json').write_text(json.dumps(m)+' ')
            with self.assertRaises(ValueError):validate(root,idx,'matched')
if __name__=='__main__':unittest.main()
