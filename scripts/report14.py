"""One paired file per relevant comparison, preserving the within-seed signs."""
import argparse,sys,subprocess,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--baseline',required=True)
a=p.parse_args();modes=json.loads((a.base/'launch_config.json').read_text())['modes']
pairs=[(m,a.baseline) for m in modes if m!=a.baseline]
pairs.extend([('v14_local','v14_broadcast'),('v14_front','v14_local'),('v14_permuted','v14_local'),
 ('v2d_refresh','v2d_geometry'),('v2d_refresh','v2d_nominal'),('v2d_persistent','v2d_refresh'),('v2d_speed','v2d_refresh'),
 ('v2d_persistent','v2d_speed'),('v2d_bind','v2d_refresh'),('v2d_persistent','v2d_anchor'),('v14_quadratic','v14_linear'),('v14_linear','v14_context'),('v14_linear','v14_shared'),('v14_front_linear','v14_linear')])
pairs.extend([('v14_front_mix','v14_front_avg'),('v14_front_mix','v14_front_lag3')])
pairs.extend([(m,'v14_context') for m in ('v14_front_linear','v14_front_lag3','v14_front_avg','v14_front_mix')])
for m,r in dict.fromkeys(pairs):
    if m in modes and r in modes:
        subprocess.run([sys.executable,str(Path(__file__).with_name('summarize_seeds.py')),'--base',str(a.base),'--candidate',m,
                        '--baseline',r,'--out',str(a.base/f'{m}_minus_{r}.csv')],check=True)
