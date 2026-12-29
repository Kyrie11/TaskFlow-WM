from tf22.common import R,HOME,code
from tf23.config import read,dump
import hashlib
OUT=R/'round25'
OLD=R/'round22/matched/jobs/main'
PREV=R/'round23/jobs'
RECENT=R/'round24/jobs'
SEEDS=(17,29,43)
GRAD=['openQuarter']
REPLAY=['goalRead','eventRead']
TASK=['offset','track','gap','margin','boundary']
RESP=['speed','project','indicator','linear','surface','observed','observedCost']
MAIN=['strong']+TASK+RESP+['combo']
ARMS=GRAD+REPLAY+MAIN
REFS={'adapter':'jointAdapter','joint':'joint','bothBack':'bothBack','goal':'goal','event':'event'}
TESTS={'strong':'normal fixedScale varyingScale','goalRead':'normal constantT noDamp half halfNew recenter',
       'eventRead':'normal noEvent oldMix emptyMix massOnly posterior',
       'track':'normal recenter noDamp','margin':'normal recenter noPair',
       'boundary':'normal noPair','surface':'normal mute noImpact flip delay fixedGate moveRecipient',
       'observedCost':'normal noImpact flip delay mute',
       'combo':'normal mute noImpact noPair recenter noTrack'}
def trials(arm):return TESTS.get(arm,'normal').split()
def kind(a):return 'refresh' if a in MAIN else 'dual'
def parent(s,a):return OLD/f'{kind(a)}-maint_{s}'
def source(s,a):
    if a in REPLAY:return RECENT/f'{a[:-4]}_{s}'
    if a in MAIN:return PREV/f'jointAdapter_{s}'
def checkpoint(s,a):
    original=source(s,a)/'last.pt'
    if a in MAIN and not original.exists():
        return parent(s,a)/'best.pt'
    return original
def signature(a,s):
    p=parent(s,a)
    files=[p/'config.json',p/'done.json']
    if a not in GRAD:
        d=source(s,a);files+=[d/'done.json',checkpoint(s,a)]
    return hashlib.sha256((code(25)+a+str(s)).encode()+b''.join(f.read_bytes() for f in files)).hexdigest()
