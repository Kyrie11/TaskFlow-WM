from tf22.common import R,HOME,code
import hashlib,json
OLD=R/'round22/matched/jobs/main'
OUT=R/'round23'
SEEDS=(17,29,43)
GRAD=['joint','cut','modular']
LOW=['smallDirect','smallCopy','smallBase']
FROZEN=['speed','support','impact','level','pulse','jointAdapter','carry','resetCarry','release']
REPLAY=['dual','refresh','base','copy','yaw']
ARMS=GRAD+LOW+FROZEN+REPLAY+['focal']
TESTS={'dual':'normal new newNull newOther noMaint newNoMaint noRel newNoRel pin branch both',
       'base':'normal dropTask dropGeo dropBoth dropYaw','copy':'normal dropTask','yaw':'normal dropYaw',
       'jointAdapter':'normal newNoPulse newNoLevel','impact':'normal drop reverse lag off',
       'carry':'normal reset','release':'normal unweighted off'}
def parent(arm):
    if arm in ['base','smallBase']:return 'base-off'
    if arm in ['copy','smallCopy']:return 'base-copy'
    if arm=='yaw':return 'base-yaw'
    if arm=='smallDirect':return 'direct-off'
    if arm in GRAD+['dual','focal','release']:return 'dual-maint'
    return 'refresh-maint'
def read(p):return json.loads(p.read_text())
def dump(p,obj):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False));q.replace(p)
def fingerprint(arm,seed):
    d=OLD/f'{parent(arm)}_{seed}'
    files=[d/'config.json',d/'done.json']
    if arm not in GRAD+LOW:files.append(d/'best.pt')
    return hashlib.sha256((code(23)+arm+str(seed)).encode()+b''.join(f.read_bytes() for f in files)).hexdigest()
