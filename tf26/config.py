"""R26 deliberately leaves taskflow and tf20..25 unchanged."""
from pathlib import Path
from tf22.common import HOME,R,code
from tf23.config import read,dump
from tf25.config import parent,SEEDS
import hashlib
OUT=R/'round26'
D=HOME/'data/womd_v11_matched'
INDEX=R/'index15'
BASE=['strong','offset']
PLAN=['bias','damp','both','anchor']
RESPONSE=['speed','project','fixed','cost','pulse','joint','markGeo','markExec','hybrid']
ARMS=BASE+PLAN+RESPONSE
EVENT=['markGeo','markExec','hybrid']
SPLITS=['val','test_id','test_ood']
# ID/OOD already appeared in historical reports. These are replication cohorts.
REPLICATE=['strong','offset','both','anchor','project','cost','markGeo','markExec','hybrid']
EXTRA={'strong':['raw','aHalf','kHalf','quarter'],'offset':['raw','noDamp'],
       'anchor':['recenter'],'cost':['mute','noCost','flip','delay','wrong'],
       'pulse':['noPulse'],'joint':['noPulse','mute'],'hybrid':['noEvent','noCost','noEventCost','noExecCost','mute','soft']}
def trials(arm,phase):
    return ['normal']+(EXTRA.get(arm,[]) if phase=='val' else [])
def source(seed):return R/'round25/jobs'/f'offset_{seed}'
def signature(arm,seed,phase):
    p=source(seed)
    files=[p/'done.json',p/'last.pt',parent(seed,'offset')/'config.json',D/'manifest.json',INDEX/'cohort.json']
    if phase!='val':files.append(OUT/'val'/f'{arm}_{seed}'/'head.pt')
    return hashlib.sha256((code(26)+arm+str(seed)+phase).encode()+b''.join(x.read_bytes() for x in files)).hexdigest()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
