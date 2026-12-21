"""Explicit, fail-closed launcher. Use python ... under nohup, no shell env defaults."""
import argparse, os, sys, json, subprocess, fcntl, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PRESETS={
 'objective':('global relative resource exposure','robust'),
 'v11':('v11_global v11_relative v11_map_raw v11_resource v11_raw v11_exposure v11_hybrid','robust'),
 'exposure':('v11_resource v11_raw v11_exposure v11_hybrid v12_exposure_pair v12_exposure_temporal v12_hybrid_temporal','robust'),
 'binding':('v11_resource v2a_refresh v2a_persistent v2b_feature_refresh v2b_feature_persistent v2b_bind_only v2b_anchor_only','robust'),
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=PRESETS,required=True);p.add_argument('--data',required=True);p.add_argument('--base',required=True);p.add_argument('--modes');p.add_argument('--objective',choices=['legacy','robust','measurement']);p.add_argument('--device',default='cuda');p.add_argument('--seeds',default='17');p.add_argument('--epochs',type=int,default=12);p.add_argument('--batch',type=int,default=8);p.add_argument('--workers',type=int,default=4);p.add_argument('--horizon',type=int,default=10);p.add_argument('--eval-horizon',type=int,default=20);p.add_argument('--samples',type=int,default=4);p.add_argument('--toy-scenes',type=int,default=64);p.add_argument('--max-scenes',type=int,default=0);p.add_argument('--reuse-complete',action='store_true');a=p.parse_args()
 os.chdir(ROOT);sys.path.insert(0,str(ROOT));from taskflow.features import MODES
 data=Path(a.data).resolve();base=Path(a.base).resolve(); manifest=data/'manifest.json'
 if not manifest.is_file():p.error(f'Missing {manifest}')
 modes=(a.modes or PRESETS[a.stage][0]).split();seeds=[int(s) for s in a.seeds.split()];obj=a.objective or PRESETS[a.stage][1]
 if not modes or not seeds or set(modes)-set(MODES) or len(set(modes))!=len(modes):p.error('Invalid modes/seeds')
 if base==data or data in base.parents or base in data.parents:p.error('Data and run directories must be separate')
 base.mkdir(parents=True,exist_ok=True)
 with (base/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  cfg=dict(stage=a.stage,data=str(data),base=str(base),modes=modes,seeds=seeds,objective=obj,device=a.device,epochs=a.epochs,batch=a.batch,workers=a.workers,horizon=a.horizon,eval_horizon=a.eval_horizon,samples=a.samples,toy_scenes=a.toy_scenes,max_scenes=a.max_scenes,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),code_sha256=hashlib.sha256(b''.join(f.read_bytes() for f in sorted([*(ROOT/'taskflow').glob('*.py'),ROOT/'scripts/run_womd_pilot.sh',Path(__file__).resolve()]))).hexdigest())
  plan=base/'launch_config.json'
  if plan.exists():
   if not a.reuse_complete or json.loads(plan.read_text())!=cfg:p.error('Existing run: use fresh --base or exact --reuse-complete')
  elif any(base.glob('seed_*')):p.error('Untracked existing checkpoints: use fresh --base')
  plan.write_text(json.dumps(cfg,indent=2));print(json.dumps(cfg,indent=2),flush=True)
  env=os.environ.copy();env.update(DATA=str(data),BASE=str(base),MODES=' '.join(modes),SEEDS=' '.join(map(str,seeds)),OBJECTIVE=obj,DEVICE=a.device,EPOCHS=str(a.epochs),BATCH=str(a.batch),WORKERS=str(a.workers),HORIZON=str(a.horizon),EVAL_HORIZON=str(a.eval_horizon),SAMPLES=str(a.samples),TOY_SCENES=str(a.toy_scenes),MAX_SCENES=str(a.max_scenes),RUN_OBS='0',RANDOM_ANCHOR='0',STRICT_RUN='1')
  status=base/'launch_status.json';status.write_text(json.dumps({'status':'running'}))
  try:
   subprocess.run(['bash',str(ROOT/'scripts/run_womd_pilot.sh')],env=env,check=True)
   splits=json.loads(manifest.read_text())['splits'];expected=[]
   for seed in seeds:
    for mode in modes:
     d=base/f'seed_{seed}'/mode;expected.extend([d/'train/best.pt',d/'train/latest.pt',d/'train/history.jsonl',d/'reactive_toy/metrics.json'])
     expected.extend(d/s/'metrics.json' for s in ('test_id','test_ood') if splits.get(s))
   missing=[str(x) for x in expected if not x.is_file()]
   if missing:raise RuntimeError(f'Missing outputs: {missing}')
  except BaseException as e:
   status.write_text(json.dumps({'status':'failed','error':str(e)}));raise
  status.write_text(json.dumps({'status':'complete','expected_files':len(expected)}))
if __name__=='__main__':main()
