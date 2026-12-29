"""No synthetic trajectories. Pass the unpacked R24 directory and original R23 directory."""
import sys,ast,json,hashlib,zipfile,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tf25.config import *
from tf25 import report
from tf25.bundle import archives,LIMIT
import pandas as pd
root,old=map(Path,sys.argv[1:])
report.PREV=old/'jobs';report.RECENT=root/'round24/jobs'
assert code(24)==read(root/'round24/report/bundle.json')['code']
assert all(report.refok(k,s) for s in SEEDS for k in REFS)
assert set(report.PAIRS.split()) <=set(REFS)|{a+(':'+t if t!='normal' else '') for a in ARMS for t in trials(a)}
assert not set(REFS)&set(ARMS)
model=Path('tf25/model.py').read_text()
for t in ast.walk(ast.parse(model)):
    if isinstance(t,ast.Assign) and getattr(t.targets[0],'id','')=='diag' and hasattr(t.value,'elts'):
        assert len(t.value.elts)==len(model.split("FIELDS='")[1].split("'")[0].split())
with tempfile.TemporaryDirectory() as d:
    folder=Path(d)
    report.summarize({},folder)
    z=pd.read_csv(folder/'paired.csv')
    x=pd.read_csv(root/'round24/report/paired.csv.gz')
    k=['contrast','group','metric']
    check=x.merge(z,on=k)
    z0=z[~z.metric.isin(['longitudinal_bias20','speed_err20','pred_to_goal20'])]
    assert len(check)==len(z0)>100,(len(check),len(z0))
    assert abs(check.mean_x-check.mean_y).max()<1.e-8
    print('real reference effects',len(check),'verified')
    files=sorted(report.RECENT.glob('*/*.csv.gz'))
    def sha(x):return hashlib.sha256(x).hexdigest()
    expect={str(p.relative_to(root)):sha(p.read_bytes()) for p in files}
    chunks=archives(folder,'R25-scenes',((str(p.relative_to(root)),p.read_bytes()) for p in files))
    recovered={}
    for part in chunks:
        p=folder/part['name']
        assert sha(p.read_bytes())==part['sha256'] and p.stat().st_size<LIMIT
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None
            for k in z.namelist():
                assert k not in recovered
                recovered[k]=sha(z.read(k))
    assert recovered==expect
    print('lossless ZIPs',len(chunks),'real CSVs',len(files))
print('verified V24 fingerprint, paths, comparisons, output field counts and archive recovery')
