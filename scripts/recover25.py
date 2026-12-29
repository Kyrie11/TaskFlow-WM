"""Repair R25 reporting without changing historical checkpoint signatures."""
import argparse,sys,json,hashlib,zipfile,fcntl
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tf25 import report,bundle
from tf25.config import OUT,ARMS,SEEDS,trials,code
from tf24.report import paired

def focal(dirs,out):
    if not all(('goalRead',s) in dirs for s in SEEDS):return
    def load(s):
        v=pd.read_csv(dirs['goalRead',s]/'focal.csv.gz',dtype={'key':str},keep_default_na=False,na_values=['','nan','NaN'])
        assert len(v)==355*5 and set(v.path)==set('online true old null trueHalf'.split())
        groups=v.groupby(['key','slot'])
        assert (groups.path.nunique()==5).all() and (groups[['tick','label']].nunique()==1).all().all()
        return v.assign(seed=s)
    z=pd.concat([load(s) for s in SEEDS])
    assert (z.groupby(['key','slot','path','label','tick']).seed.nunique()==3).all()
    rows=[]
    for g,sel in [('new',z.label>0),('open',z.label==0),('new10',(z.label>0)&(z.tick<=10)),('open10',(z.label==0)&(z.tick<=10))]:
        for m in 'ade fde first5 next5 accel brake valid_mass speed5 jerk5'.split():
            v=z[sel].pivot(index=['key','seed','slot'],columns='path',values=m)
            if g.startswith('open'):pd.testing.assert_series_equal(v.true,v['null'],check_names=False)
            for contrast in ['true online','true old','true null','true trueHalf','trueHalf null','null old','trueHalf online','null online']:
                a,b=contrast.split()
                w=(v[a]-v[b]).dropna().groupby(level=['key','seed']).mean().unstack('seed')
                if len(w)>1:
                    assert w.notna().all().all()
                    rows.append(paired(w,None,contrast,g,m)[0])
    pd.DataFrame(rows,columns='contrast group metric n s17 s29 s43 mean lo hi median negative ties omit3'.split()).to_csv(out/'focal.csv',index=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--offline',type=Path,help='directory of the original 12 R25 ZIPs')
    ap.add_argument('--dest',type=Path)
    a=ap.parse_args()
    report.focus=focal
    if not a.offline:
        if not OUT.is_dir():raise FileNotFoundError(OUT)
        with (OUT/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return 0 if bundle.pack() else 2
    if not a.dest:ap.error('--dest required for offline audit')
    a.dest.mkdir(parents=True,exist_ok=True)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        def unpack(p):
            with zipfile.ZipFile(p) as z:
                for name in z.namelist():
                    assert name.startswith('round25/') and '..' not in name and not (root/name).exists()
                    z.extract(name,root)
        unpack(a.offline/'R25-report-01.zip')
        meta=json.loads((root/'round25/report/bundle.json').read_text())
        assert code(25)==meta['code'] and meta['complete']==len(ARMS)*3
        for x in meta['details']:
            p=a.offline/x['name']
            assert p.parent==a.offline and hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256']
            unpack(p)
        dirs={}
        for arm in ARMS:
            for s in SEEDS:
                d=root/'round25/jobs'/f'{arm}_{s}'
                m=json.loads((d/'done.json').read_text())
                assert (m['arm'],m['seed'],m['code'],m['smoke'])==(arm,s,meta['code'],False)
                assert {p.stem.split('.')[0] for p in d.glob('*.csv.gz')}==set(trials(arm))|({'focal'} if arm=='goalRead' else set())
                dirs[arm,s]=d
        report.PREV=report.RECENT=root/'no_external_refs'
        report.PAIRS+='\n'+'\n'.join(['linear speed','observedCost project','observedCost speed','observedCost indicator','surface:mute strong','observedCost:mute strong','combo:mute boundary','combo:noTrack surface','eventRead:massOnly eventRead:emptyMix','eventRead:oldMix eventRead:emptyMix','track:recenter offset','goalRead:half goalRead:halfNew'])
        report.summarize(dirs,a.dest)
        print('Verified scene ZIPs:',len(meta['details']),'jobs:',len(dirs),'offline: no V23/24 external references')
if __name__=='__main__':sys.exit(main())
