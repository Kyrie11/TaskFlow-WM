"""Real R20 aggregation invariants and isolated rectangle geometry identities."""
import sys
from pathlib import Path
import pandas as pd,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from tf21.footprint import margin
for table,arm,rows in [('old','cut-off_best',198),('focus_main','prior-maint_best',66)]:
    t=pd.read_csv(here/'out'/(table+'.csv'))
    z=t.query('group=="early" and metric=="ade" and arm==@arm').set_index('contrast')
    assert (z.scenes==27).all() and (z.rows==rows).all() and len(z)==13
    d=z.delta
    np.testing.assert_allclose(d['true-pin'],d['true-null']+d['null-pin'],atol=1e-10)
    np.testing.assert_allclose(d['true-null'],d['true-wrong']+d['wrong-null'],atol=1e-10)
    np.testing.assert_allclose(d['true-online'],d['true-clock']+d['clock-online'],atol=1e-10)
    if table=='old':
        q=t.query('arm=="best"').pivot(index=['group','metric'],columns='contrast',values='delta')
        np.testing.assert_allclose(q.total,q.curvature+q.acceleration,atol=1e-10)
    else:
        v=pd.read_csv(here/'out/derived_mm.csv')
        v=v.query('group=="contest_early"').set_index('contrast').delta
        np.testing.assert_allclose(v['prior-maint true-base']-v['prior-maint online-base'],1000*d['true-online'],atol=1e-6)
# No driving data generated. Unit checks of the static box distance operator.
a=np.zeros((1,1,1,3));b=np.array([[4.,0.,0.],[4.,0.,np.pi/2],[0.,0.,0.]])
np.testing.assert_allclose(margin(a,b,4,2,4,2).ravel(),[0.,1.,-2.],atol=1e-12)
np.testing.assert_allclose(margin(a,b,4,2,3,1),margin(b,a,3,1,4,2))
print('R20 path closure, paired scene reconstruction and projection checks passed')
