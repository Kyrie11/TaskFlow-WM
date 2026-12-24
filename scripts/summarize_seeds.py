"""Summarize one pair across training seeds and paired scenes without torch."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def read(f):
    rows={}
    with f.open() as stream:
        for row in csv.DictReader(stream):
            sid=row['sid']
            if sid in rows:raise ValueError(f'Duplicate {sid}')
            rows[sid]=row
    return rows

def main():
    p=argparse.ArgumentParser()
    for key in ['base','candidate','baseline','out']:p.add_argument('--'+key,required=True)
    a=p.parse_args();base=Path(a.base);config=json.loads((base/'launch_config.json').read_text())
    if json.loads((base/'launch_status.json').read_text())['status']!='complete':raise ValueError('Stage incomplete')
    seeds=config['seeds'];rng=np.random.default_rng(302);results=[]
    if len(seeds)>1 and config.get('eval_seed') is None:raise ValueError('Use --eval-seed to isolate training seed effects')
    for split,metrics in [('test_id','ade_m fde_m energy_m near_velocity_mae_2s moving_ade_m slow_ade_m actor_frame_long_mae_m actor_frame_lat_mae_m matched_collision_tick_fraction jerk_abs_mean substep_lateral_acc_gt5_fraction moving_jerk slow_jerk moving_jerk_gt8 slow_jerk_gt8'),('test_ood','ade_m fde_m energy_m near_velocity_mae_2s moving_ade_m slow_ade_m actor_frame_long_mae_m actor_frame_lat_mae_m matched_collision_tick_fraction jerk_abs_mean substep_lateral_acc_gt5_fraction moving_jerk slow_jerk moving_jerk_gt8 slow_jerk_gt8'),('reactive_toy','response_path_velocity_mae first_path_mae second_path_mae parallel_abs leader_abs response_path_affected_mae response_path_false_abs response_peak_velocity_mae response_missed_onset_fraction response_onset_mae_s R_follower_velocity_mae_2s'),('matched/shape_contrast','response_shape_velocity_mae first_follower_shape_mae parallel_shape_false_abs second_shape_error leader_shape_error')]:
        if split.startswith('matched') and not config.get('matched'):continue
        if split in ("test_id","test_ood") and not json.loads((base/"data_manifest.json").read_text())["splits"].get(split):continue
        byseed=[[read(base/f'seed_{s}'/m/split/'scenes.csv') for m in (a.candidate,a.baseline)] for s in seeds]
        ids=sorted(byseed[0][0])
        if any(sorted(z)!=ids for pair in byseed for z in pair):raise ValueError('Different scenarios')
        for key in metrics.split():
            groups={}
            for sid in ids:
                rows=[[z[sid].get(key) for z in pair] for pair in byseed]
                if all(x for pair in rows for x in pair):
                    groups.setdefault(sid.split(':')[0],[]).append(np.array(rows,float))
            if not groups:continue
            z=np.stack([np.mean(q,axis=0) for q in groups.values()])
            diff=z[:,:,0]-z[:,:,1]
            n=len(z);by=diff.mean(0);v=diff.mean(1)
            boot=np.concatenate([rng.choice(v,size=(100,n)).mean(1) for _ in range(30)])
            lo,hi=np.percentile(boot,[2.5,97.5])
            results.append(dict(split=split,metric=key,clusters=n,baseline=z[:,:,1].mean(),candidate=z[:,:,0].mean(),delta=by.mean(),scene_lo=lo,scene_hi=hi,seed_sd=by.std(ddof=1) if len(seeds)>1 else None,**{f'seed_{s}':val for s,val in zip(seeds,by)}))
    if not results:raise ValueError('No metrics')
    with Path(a.out).open('x',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':main()
