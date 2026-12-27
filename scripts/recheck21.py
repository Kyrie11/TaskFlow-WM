"""Use unmodified V20 modules for exact seed replications and recovery."""
import argparse
from types import SimpleNamespace
import flow20 as f
from tf20 import report
p=argparse.ArgumentParser();p.add_argument('mode',choices=['recover','repeat','pool','plan'])
p.add_argument('--gpus',nargs='+',default=['0','1']);p.add_argument('--jobs',type=int,default=1)
a=p.parse_args()
old=f.OUT;out=old.parent/'round21'
arms='base-off direct-off refresh-off refresh-maint prior-maint prior-range prior-off rule-off prior-impact prior-bound rule-maint'
assert f.code(False)=='b5595ac9640f2eaa31b054768115dd5c8fdff9969635448369eea96a7d24089a'
if a.mode=='recover':
    root=old/'wide/jobs/roles'
    if not (root/'plan.json').exists():raise SystemExit('V20 wide plan missing')
    expected=f.read(root/'plan.json')['jobs']
    absent=[k for k in expected if not (root/k/'done.json').is_file()]
    if absent and absent!=['prior-mod_17']:raise SystemExit('Unexpected missing V20 jobs '+str(absent))
    if not absent and (root/'status.json').exists() and not f.read(root/'status.json')['partial']:raise SystemExit(0)
    profile='wide';stages=['types'];name='roles';seeds=[17]
else:
    f.OUT=out/'replication'
    profile='matched';stages=['verify'];f.FAMILIES['verify']=arms;name='rep';seeds=[29,43]
    report.PAIRS+='\nrefresh-maint base-off\nprior-bound prior-maint\nprior-bound base-off\nprior-maint direct-off\nrule-maint base-off\nrule-maint rule-off\nrule-maint prior-maint\nrule-maint refresh-maint\nrule-maint rule-off prior-maint prior-off'
    # Complete the missing cell of the Rule/Prior by Off/Maint factorial.
    original=f.plan
    def extend(a):
        base,v15,cfg=original(a)
        extra='rule-maint_17'
        cfg[extra]=dict(cfg['rule-maint_29'],seed=17,out=str(base/extra))
        return base,v15,cfg
    f.plan=extend
if a.mode=='pool':
    roots={k+'_'+str(s):(old if s==17 else f.OUT)/'matched/jobs'/('main' if s==17 else 'rep')/(k+'_'+str(s)) for k in arms.split() for s in [17,29,43]}
    roots['rule-maint_17']=f.OUT/'matched/jobs/rep/rule-maint_17'
    if not all((d/'done.json').exists() for d in roots.values()):raise SystemExit('Incomplete, refusing pooled comparison')
    dest=f.OUT/'pooled';dest.mkdir(parents=True,exist_ok=True);report.report(dest,roots,sources=roots)
else:
    opts=SimpleNamespace(stages=stages,name=name,profile=profile,seeds=seeds,budget=100,workers=1,eval_batch=16,horizon=20,samples=8,splits='val',replicate=False,command='plan' if a.mode=='plan' else 'run',gpus=a.gpus,jobs=a.jobs)
    f.train(opts)
