"""In-domain controlled *toy* training. Does not train on WOMD. No response labels."""
from pathlib import Path
import sys,json,argparse,io,contextlib,csv,os
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from types import SimpleNamespace as NS
import numpy as np
from taskflow.synthetic import item
from taskflow.data import Writer
from taskflow import train,reactive,evaluate

def fit(job):
    root,seed,mode=job
    data=root/'toy'; dest=root/str(seed)/mode
    args=NS(data=str(data),out=str(dest/'train'),mode=mode,seed=seed,epochs=12,batch_size=32,workers=0,device='cpu',hidden=64,lr=0.0005,horizon=10,warmup=2,objective='measurement',random_anchor=False,max_batches=0,max_val_batches=0)
    with contextlib.redirect_stdout(io.StringIO()):
        train.run(args)
        ckpt=dest/'train/best.pt'
        common=['--ckpt',str(ckpt),'--device','cpu','--samples','4','--seed','17']
        sys.argv=['evaluate','--data',str(data),'--out',str(dest/'id'),'--workers','0','--batch-size','16','--batch-samples']+common
        evaluate.main()
        for tag in ['toy','matched']:
            sys.argv=['reactive','--toy-data',str(data),'--out',str(dest/tag),'--scene-batch','16']+common+(['--matched'] if tag=='matched' else [])
            reactive.main()
    row=dict(mode=mode,seed=seed)
    for tag,fields in [('id','ade_m energy_m jerk_abs_mean'),('toy','response_path_velocity_mae response_path_zero_mae response_path_affected_mae response_path_false_abs response_missed_onset_fraction first_path_mae second_path_mae parallel_abs leader_abs early_non_ego_state_max_abs'),('matched/shape_contrast','truth_response_shape_velocity_abs response_shape_velocity_mae first_follower_shape_mae first_follower_zero_mae parallel_shape_false_abs')]:
        res=json.loads((dest/tag/'metrics.json').read_text())['groups']['all']
        row.update({k:res[k]['mean'] for k in fields.split()})
    print(seed,mode,row['response_path_velocity_mae'],flush=True)
    return row
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('csv',type=Path);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--extra',action='store_true');a=p.parse_args()
    w=Writer(a.root/'toy',128)
    for tag,n,offset in [('train',192,310000),('val',48,410000),('test_id',64,510000)]:
        for i in range(n):w.add(tag,item(offset+i))
    w.close({'dataset':'synthetic-toy','dt':.1,'anchor':10})
    modes='v13_velocity_init v14_broadcast v14_local v14_front v14_permuted v14_surface_off v14_linear v14_quadratic'.split()
    if a.extra:modes="v14_shared v14_context v14_front_linear".split()
    with ProcessPoolExecutor(a.workers) as ex:
        rows=list(ex.map(fit,[(a.root,s,m) for m in modes for s in [17,29,43]]))
    with a.csv.open('x',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
