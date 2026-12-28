from pathlib import Path
import os,json,zipfile,fcntl,contextlib
d=Path(os.environ.get('TF_HOME','/data0/senzeyu2/TaskFlow-WM'))/'runs';new=d/'round22'

zfile=d/'TaskFlow-WM-R22-upload.zip';report={}
assert new.is_dir()
keep=set('plan.json cluster.csv.gz status.json config.json done.json doctor.json parents22.json paired.csv summary.csv guard.csv factor_summary.csv risk22.csv noise22.csv support22.csv scale22.csv scale_scene22.csv.gz focal_scene22.csv.gz focal22.csv residual22.csv risk_scene.csv physical22.csv physical22.svg physical_pairs.csv memory21.csv innovation21.csv frozen21.csv frozen_scene.csv train.jsonl gradient.jsonl planning.csv planning.json'.split())
with contextlib.ExitStack() as stack:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from tf22.common import code
    for p in new.rglob('plan.json'):
        if 'incomplete' in p.parts or not p.exists():continue
        lock=stack.enter_context((p.parent/'.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tags=json.loads(p.read_text())['jobs']
        report[str(p.parent.relative_to(d))]=dict(expected=len(tags),missing=[t for t in tags if not (p.parent/t/'done.json').exists()],summary=(p.parent/'paired.csv').exists())
    with zipfile.ZipFile(zfile.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for root in [new]:
            for p in root.rglob('*'):
                if not p.is_file() or p.is_symlink() or 'incomplete' in p.parts:continue
                path=p.relative_to(d).as_posix()
                if p.name in keep or p.name.endswith('.timing.json'):z.write(p,path)
                if p.suffix=='.log':
                    with p.open('rb') as h:
                        h.seek(max(0,p.stat().st_size-6000));z.writestr(path+'.tail',h.read())
        z.writestr('bundle22.json',json.dumps(dict(queues=report,code=code(22),files=z.namelist()),indent=2))
    with zipfile.ZipFile(zfile.with_suffix('.tmp')) as z:assert z.testzip() is None
    zfile.with_suffix('.tmp').replace(zfile)
print(report);print(zfile,zfile.stat().st_size)
