"""Two-seed descriptive mechanism stratification. No attribution to a pretreatment group."""
import sys
from pathlib import Path
import pandas as pd, numpy as np
root=Path(sys.argv[1]);files=[root/f'jobs/focal_{i}/focal.csv.gz' for i in (17,43)]
f=pd.concat([pd.read_csv(p).assign(seed=i) for p,i in zip(files,(17,43))])
out=[]
for label,d,b in [('new',f[f.label>0],'true'),('open',f[f.label==0],'pin')]:
    v=d.pivot(index=['key','slot','seed'],columns=['path','maint'],values=['ade','accel','fde','curvature'])
    delta=lambda k:v[k,b,1]-v[k,b,0]
    active=delta('accel').abs().gt(1e-5)
    assert np.max(np.abs(delta('curvature')))<1e-5
    for n,t in [('any',active|~active),('active',active),('inactive',~active)]:
        out.append(dict(group=label,subset=n,actor_seed=t.sum(),accel_abs=delta('accel')[t].abs().mean(),
            curvature_abs=delta('curvature')[t].abs().mean(),ade_mm=delta('ade')[t].mean()*1000,
            fde_mm=delta('fde')[t].mean()*1000,changed_ade=(delta('ade')[t].abs()>1e-6).sum()))
a=pd.DataFrame(out);print(a.to_string(index=False))
a.to_csv(Path(__file__).with_name('focal_use.csv'),index=False)
