from tf22.common import R,HOME,code
from tf23.config import read,dump
import hashlib
OUT=R/'round24'
OLD=R/'round22/matched/jobs/main'
PREV=R/'round23/jobs'
SEEDS=(17,29,43)
GRAD=['openBack','bothBack']
CONTROL=['reactive','raw','instant','goal','bridge','event','speed24','active24','expo24']
ARMS=GRAD+CONTROL
REFS={'joint':'joint/normal','cut':'cut/normal','refresh':'refresh/normal','adapter':'jointAdapter/normal','dual':'dual/normal','new':'dual/new','both':'dual/both','copy':'copy/normal'}
TESTS={'goal':'normal noGoal recenter fixedT empty pin alternate',
       'bridge':'normal noMemory noPulse empty pin alternate fixedScale varyingScale',
       'event':'normal noEvent posterior',
       'expo24':'normal noImpact flip delay noResponse'}
def trials(arm):return TESTS.get(arm,'normal').split()
def parent(seed):return OLD/f'dual-maint_{seed}'
def signature(arm,seed):
    d=parent(seed)
    return hashlib.sha256((code(24)+arm+str(seed)).encode()+b''.join((d/n).read_bytes() for n in ('config.json','done.json','best.pt'))).hexdigest()
