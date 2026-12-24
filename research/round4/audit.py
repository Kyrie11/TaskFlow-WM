"""Recompute V13 from the five unique result zip files (never double-count summary)."""
import argparse,hashlib,io,json,zipfile
from pathlib import Path
import pandas as pd
import numpy as np
seeds=[17,29,43]
stages={'free_binding':'R F P B A','control':'M V','mechanism':'R E S N K G T','residual':'N L'}
splits={'id':'test_id','ood':'test_ood','toy':'reactive_toy','shape':'matched/shape_contrast'}
modes='v11_resource v2b_feature_refresh v2b_feature_persistent v2c_feature_bind_only v2c_feature_anchor_only v11_resource v13_velocity_init v11_exposure v13_ego_only v13_no_self v13_mask v13_generic v13_typed v13_residual'.split()
code=dict(zip('RFPBAMVESNKGTL',modes))
def meanrows(a):
    return a.groupby(a.index.str.split(':').str[0]).mean()
def audit(root,out):
    out.mkdir(parents=True,exist_ok=True)
    data={}; checks=[]; times=[]; plans=[]; names=[]; stats=[]
    def get(f):return json.loads(z.read(f))
    def read(path):
        x=pd.read_csv(io.BytesIO(z.read(path+'/scenes.csv')),dtype={'sid':str},float_precision='round_trip').set_index('sid').sort_index()
        assert x.index.is_unique
        x=x.drop(columns=['layout','near_ego'])
        g=get(path+'/metrics.json'); c=g['config']
        assert c['seed']==17 and c['samples']==4 and c['horizon']==20
        assert not c.get('logged_ego') and not c.get('profile_suite')
        if 'manifest_sha256' in g:assert g['manifest_sha256']==plans[0][0]
        y=meanrows(x); vals=g['groups']['all']
        for k in y:
            if y[k].count():
                assert vals[k]['n']==y[k].count()
                checks.append(abs(vals[k]['mean']-y[k].mean()))
        return x
    for stage,ids in stages.items():
        with zipfile.ZipFile(root/f'v13_{stage}_results.zip') as z:
            c=get('launch_config.json')
            assert get('launch_status.json')['status']=='complete'
            assert c['seeds']==seeds and c['modes']==[code[i] for i in ids.split()]
            assert c['manifest_sha256']==hashlib.sha256(z.read('data_manifest.json')).hexdigest()
            assert c['objective']==('measurement' if stage=='control' else 'robust')
            plans.append(tuple(c[k] for k in 'manifest_sha256 code_sha256 eval_seed epochs batch horizon eval_horizon samples'.split()))
            assert len(set(plans))==1 and plans[0][2:]==(17,12,8,10,20,4)
            jobs=get('parallel_status.json')['jobs']
            assert len(jobs)==len(ids.split())*3 and all(j['status']=='complete' for j in jobs)
            span=max(j['start_s']+j['elapsed_s'] for j in jobs)-min(j['start_s'] for j in jobs)
            for j in jobs:
                base=f"seed_{j['seed']}/{j['mode']}"
                tc=get(base+'/train/config.json')
                assert tc['objective']==c['objective'] and tc['batch_size']==8 and tc['seed']==j['seed'] and tc['manifest_sha256']==plans[0][0]
                h=[json.loads(l) for l in z.read(base+'/train/history.jsonl').splitlines()];assert len(h)==12
                total=sum(q['seconds'] for q in h)
                times.append(dict(stage=stage,mode=j['mode'],seed=j['seed'],gpu=j['gpu'],pipeline_s=j['elapsed_s'],train_val_s=total,other_s=j['elapsed_s']-total,best=min(h,key=lambda q:q['val_motion'])['epoch'],stage_span_s=span,jobs_per_hour=len(jobs)*3600/span,**h[-1]['train']))
            for i in ids.split():
                names.append(dict(stage=stage,key=i,mode=code[i],objective=c['objective']))
                for s in seeds:
                    d=f'seed_{s}/{code[i]}'
                    for tag,split in splits.items():
                        x=read(d+'/'+split)
                        if (tag,i,s) in data:pd.testing.assert_frame_equal(data[tag,i,s],x,check_exact=True)
                        data[tag,i,s]=x
    with zipfile.ZipFile(root/'v13_matched_existing_results.zip') as z:
        for m in sorted({f.split('/')[0] for f in z.namelist() if '/shape_contrast/scenes.csv' in f}):
            data['old',m,17]=read(m+'/shape_contrast')
    for (tag,i,s),x in list(data.items()):
        if tag=='toy':
            for k,label in [('brake','-2'),('accel','+2')]:
                data[k,i,s]=x.loc[x.index.str.endswith(':'+label)]
    rng=np.random.default_rng(401)
    summary=[]; paired=[]
    for tag in ['id','ood','toy','brake','accel','shape','old']:
        ss=seeds if tag!='old' else [17]
        models=sorted({m for k,m,s in data if k==tag})
        d={}; ids=None
        for i in models:
            for s in ss:
                x=data[tag,i,s]
                if ids is None:ids=x.index
                assert ids.equals(x.index)
                t=meanrows(x);d[i,s]=t
                for col in t:
                    if t[col].count():stats.append(dict(split=tag,key=i,seed=s,metric=col,n=t[col].count(),value=t[col].mean(),maximum=t[col].max()))
        assert len(t)=={'id':751,'ood':4071}.get(tag,64)
        contrasts={a+'-'+b:{a:1,b:-1} for a,b in ['MR','VM','VR','ER','SR','NR','NE','ES','KR','GR','TR','GK','TK','NG','NT','GT','LN','LR','FR','PR','BF','AF','PB','PA','PF','VF']}
        for a,b,c,e,label in [('P','B','A','F','bind'),('N','G','T','K','channels'),('E','S','N','R','delivery')]:
            contrasts[label+'_x']={a:1,b:-1,c:-1,e:1}
            contrasts[label+'_main1']={a:.5,b:.5,c:-.5,e:-.5}
            contrasts[label+'_main2']={a:.5,c:.5,b:-.5,e:-.5}
        if tag=='old':
            contrasts={a+'-'+b:{a:1,b:-1} for a in models for b in ('v11_resource','v11_exposure','v12_exposure_temporal') if a!=b}
        zeros={'response_shape_velocity_mae':'truth_response_shape_velocity_abs','first_follower_shape_mae':'first_follower_zero_mae','response_path_velocity_mae':'response_path_zero_mae'}
        columns=set.intersection(*(set(x) for x in d.values()))
        focus='ade_m fde_m energy_m near_velocity_mae_2s jerk_abs_mean moving_ade_m slow_ade_m moving_velocity_mae slow_velocity_mae actor_frame_lat_mae_m actor_frame_long_mae_m substep_lateral_acc_gt5_fraction matched_collision_tick_fraction lane_dist_gt4_fraction velocity_mae_2s heading_mae_rad response_path_velocity_mae response_path_affected_mae response_path_false_abs response_shape_velocity_mae first_follower_shape_mae parallel_shape_false_abs response_peak_velocity_mae response_missed_onset_fraction response_onset_mae_s R_follower_velocity_mae_2s affected_signed_bias_2s R_direction_accuracy_2s'.split()
        for col in focus:
            if col not in columns:continue
            arr={i:np.stack([d[i,s][col].values for s in ss],1) for i in models}
            pairs=contrasts.copy()
            if col in zeros:
                arr['zero']=np.stack([d[models[0],s][zeros[col]].values for s in ss],1)
                pairs.update({i+'-zero':{i:1,'zero':-1} for i in models})
            mask=np.isfinite(np.stack(list(arr.values()))).all((0,2))
            n=mask.sum()
            if not n:continue
            arr={k:v[mask] for k,v in arr.items()}
            # One resampling matrix per metric. Resample sources and (as a sensitivity) seeds.
            feasible={k:q for k,q in pairs.items() if set(q)<=set(arr)}
            diffs=np.stack([sum(arr[k]*c for k,c in q.items()) for q in feasible.values()],2)
            den=np.stack([arr[list(q)[1]].mean(1) if len(q)==2 else np.zeros(n) for q in feasible.values()],1)
            boots=[]; bs=[]; base=[]
            for _ in range(30):
                w=np.array([np.bincount(row,minlength=n) for row in rng.integers(n,size=(100,n))])/n
                z=(w@diffs.reshape(n,-1)).reshape(100,len(ss),-1)
                boots.append(z.mean(1));base.append(w@den)
                bs.append(z[np.arange(100)[:,None],rng.integers(len(ss),size=(100,len(ss)))].mean(1))
            boot=np.concatenate(boots);db=np.concatenate(base)
            lo,hi=np.quantile(boot,[.025,.975],0);l2,h2=np.quantile(np.concatenate(bs),[.025,.975],0)
            ratio=np.divide(boot,db,out=np.full_like(boot,np.nan),where=db>0)
            for j,k in enumerate(feasible):
                sd=diffs[:,:,j].mean(0)
                paired.append(dict(split=tag,metric=col,contrast=k,n=n,delta=sd.mean(),scene_lo=lo[j],scene_hi=hi[j],cross_lo=l2[j],cross_hi=h2[j],relative_upper=np.quantile(ratio[:,j],.975),seed_sd=sd.std(ddof=1) if len(ss)>1 else None,**{f'd{s}':v for s,v in zip(ss,sd)}))
    df=pd.DataFrame(stats);df.to_csv(out/'by_seed.csv',index=False)
    df.groupby(['split','metric','key']).value.mean().unstack().to_csv(out/'means.csv')
    pd.DataFrame(names).to_csv(out/'modes.csv',index=False)
    pd.DataFrame(times).to_csv(out/'seconds.csv',index=False)
    p=pd.DataFrame(paired); p.to_csv(out/'paired.csv',index=False)
    err=[]
    if (root/'v13_free_binding_summary.zip').exists():
        with zipfile.ZipFile(root/'v13_free_binding_summary.zip') as z, zipfile.ZipFile(root/'v13_free_binding_results.zip') as u:
            assert all(z.read(f)==u.read(f) for f in u.namelist())
            for f,k in zip(['identity','anchor','persistence','identity_fixed_anchor'],['B-F','P-B','P-F','P-A']):
                for row in pd.read_csv(io.BytesIO(z.read(f+'.csv'))).itertuples():
                    tag={v:t for t,v in splits.items()}[row.split]
                    v=p[(p.split==tag)&(p.metric==row.metric)&(p.contrast==k)]
                    assert len(v)==1 and int(v.n.iloc[0])==row.clusters
                    err.append(abs(v.delta.iloc[0]-row.delta))
    assert max(checks+err)<1e-9
    verify=dict(config=plans[0],jobs=len(times),metrics=len(checks),max_abs_error=max(checks),duplicate_pairs='R,N exact',summary_checked=len(err),summary_error=max(err,default=None))
    print(verify);(out/'audit.json').write_text(json.dumps(verify,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('zip_directory',type=Path);a.add_argument('out',type=Path);args=a.parse_args();audit(args.zip_directory,args.out)
