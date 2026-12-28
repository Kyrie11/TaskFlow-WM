from pathlib import Path
import sys
import pandas as pd,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from tf22.common import code,source
from tf22.support import fit
assert code(21)=='621e907e16d1a64a801474b75769781363fe088ecddea8f8066e7b632016dca7'
assert code(20)=='b5595ac9640f2eaa31b054768115dd5c8fdff9969635448369eea96a7d24089a'
d=pd.read_csv(here/'out/derived_x1000.csv')
t=d.query('group=="all" and metric=="ade"').set_index('contrast')
np.testing.assert_allclose(t.loc['nom_mean','mean']+t.loc['rest_mean','mean'],-7.8143773,atol=.0001)
q=pd.read_csv(here/'out/focal_gap.csv')
for _,v in q.groupby(['arm','path']):
 assert v.ref.nunique()==2
 np.testing.assert_allclose(v.average_mm,v[['s17','s29','s43']].mean(1))
assert source('dual-maint',17)[1]==21 and source('refresh-maint',43)[1]==20
assert source('base-copy',29)==(None,None)
print('V20/21 fingerprints, checkpoint routing, paired decomposition and seed averages passed')
