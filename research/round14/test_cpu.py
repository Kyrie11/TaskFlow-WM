"""Run from the project root. Pass the joined V23 directory, with jobs/ and paired.csv."""
import hashlib,sys,tempfile,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tf24.bundle import archives,LIMIT
from tf24.config import code
import json
root=Path(sys.argv[1])
assert code(23)==json.loads((root/'bundle.json').read_text())['code']
def digest(b):return hashlib.sha256(b).hexdigest()
with tempfile.TemporaryDirectory() as f:
    files=sorted((root/'jobs').glob('*/*.csv.gz'))
    expect={str(p.relative_to(root)):digest(p.read_bytes()) for p in files}
    chunks=archives(Path(f),'R24-scenes',((str(p.relative_to(root)),p.read_bytes()) for p in files))
    assert len(chunks)>1
    recovered={}
    for part in chunks:
        p=Path(f)/part['name']
        assert digest(p.read_bytes())==part['sha256'] and p.stat().st_size<LIMIT
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None
            for k in z.namelist():
                assert k not in recovered
                recovered[k]=digest(z.read(k))
    assert recovered==expect
    print('verified 23 fingerprint, lossless independent archives',len(chunks),'for',len(files),'real tables')
