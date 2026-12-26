"""Two-fold scale selection on development scenes. Same noise draws across arms.
No test set tuning, no labels used by the policy. Mean marginal energy plus coverage diagnostics."""
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
GRID=[(1.,1.),(.75,.75),(.5,.5),(.75,1.),(1.,.75),(.5,.75),(.75,.5)]
def summarize(t,out):
    from .report import boot
    result=[];choice={}
    for name,d in t.groupby('name'):
        cross=[]
        for k in [0,1]:
            fit=d[(d.fold!=k)&(d.group=='all')].groupby('arm').energy.mean()
            assert len(fit)==len(GRID)
            best=int(fit.idxmin());choice[name+str(k)]=GRID[best]
            cross.append(d[(d.fold==k)&(d.arm==best)])
        for label,e in [('original',d[d.arm==0]),('fixed75',d[d.arm==1]),('crossfit',pd.concat(cross))]:
            for g,v in e.groupby('group'):
                v=v.set_index('sid').sort_index()
                ref=d[(d.arm==0)&(d.group==g)].set_index('sid').sort_index()
                assert v.index.is_unique and v.index.equals(ref.index)
                row=dict(model=name,scale=label,group=g,scenes=len(v))
                for metric in 'energy ibs miss false_positive rate observed coverage_v coverage_lat width_v width_lat'.split():
                    diff=(v[metric]-ref[metric]).values
                    row[metric]=v[metric].mean();row[metric+'_delta']=diff.mean()
                    row[metric+'_lo'],row[metric+'_hi']=boot(diff)
                result.append(row)
    pd.DataFrame(result).to_csv(out/'calibration.csv',index=False)
    (out/'calibration.json').write_text(json.dumps(dict(grid=GRID,choice=choice,scales='control logit noise [longitudinal, curvature]',coverage='order stats 2..15 of 16; nominal 13/17 under continuous exchangeability',scope='two-fold val conditional on val-selected checkpoint, not a fresh test'),indent=2))
def main():
    import torch
    from .experiment import data,prepare,build,temporal
    from taskflow.model import rollout
    from taskflow.fast_eval import duplicate
    from taskflow.common import move
    a=argparse.ArgumentParser();a.add_argument('--queue',type=Path,required=True)
    a.add_argument('--jobs',nargs='+',default=['base-off_17','base-long_17','split-link_17'])
    args=a.parse_args();root=args.queue;rows=[]
    cfg=json.loads((root/'plan.json').read_text());dev='cuda'
    with torch.no_grad():
        for tag in args.jobs:
            d=root/tag
            assert (d/'done.json').exists()
            c=json.loads((d/'config.json').read_text())
            assert all(c[k]==cfg[k] for k in ('data_sha','index_hash','code_sha'))
            h=hashlib.sha256()
            for folder in ('taskflow','tf19'):
                for f in sorted(Path(folder).glob('*.py')):h.update(f.read_bytes())
            assert h.hexdigest()==c['code_sha']
            opts=SimpleNamespace(**c);opts.eval_batch=6;opts.workers=1
            net=build(c['ref'],c['surface'],c['hidden'],c['jerk']).to(dev)
            net.load_state_dict(torch.load(d/'best.pt',map_location=dev,weights_only=True)['state']);net.eval()
            gen=torch.Generator(device=dev).manual_seed(1919)
            for raw in data(opts,'val'):
                b,q,_=prepare(net,move(raw,dev))
                y=b['x'][:,11:31];x=b['x'][:,10];valid=b['valid'][:,10:31].all(1);valid[:,0]=False
                S=16;B,N=valid.shape
                batch=duplicate(b,S)
                noise=torch.randn((S*B,20,N,2),generator=gen,device=dev)
                batch['reset_uniform']=torch.rand((S*B,N),generator=gen,device=dev)
                batch['mark_uniform']=torch.rand((S*B,N),generator=gen,device=dev)
                gr={'all':valid,'moving_front':valid&(q['anchor']==1)&(x[...,3]>1),'moving_change':valid&(q['group']==2)&(x[...,3]>1)}
                for arm,scale in enumerate(GRID):
                    u=rollout(net,batch,10,20,noise=noise*noise.new_tensor(scale))['x'].unflatten(0,(S,B))
                    temp=temporal(u,y,x)
                    # U-statistic over all distinct sample pairs.
                    pos=u[...,:2]
                    ener=(pos-y[None,...,:2]).norm(dim=-1).mean(0)
                    ener-=sum((pos[i]-pos[:i]).norm(dim=-1).sum(0) for i in range(1,S))/(S*(S-1))
                    h0=x[...,2];e=pos[:,:,-1]-y[None,:,-1,:,:2]
                    lat=e[...,1]*h0.cos()-e[...,0]*h0.sin()
                    vs=u[:,:,-1,:,3]-y[None,:,-1,:,3]
                    def stats(z):
                        v=z.sort(0).values
                        return ((v[1]<=0)&(v[-2]>=0)).float(),v[-2]-v[1]
                    cv,wv=stats(vs);cl,wl=stats(lat)
                    met=torch.stack([ener.mean(1),temp['onset_ibs'],temp['onset_miss_mass'],temp['onset_false_mass'],temp['onset_pred'],temp['onset_rate'],cv,cl,wv,wl],-1)
                    for g,m in gr.items():
                        mean=((met*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)).cpu().numpy()
                        for i in np.where(m.any(-1).cpu().numpy())[0]:
                            sid=hashlib.sha256(b['sid'][i].encode()).hexdigest()
                            rows.append([tag,sid,int(sid,16)%2,g,arm,*mean[i]])
            print(tag,'scored',flush=True)
    t=pd.DataFrame(rows,columns='name sid fold group arm energy ibs miss false_positive rate observed coverage_v coverage_lat width_v width_lat'.split())
    summarize(t,root)
if __name__=='__main__':main()
