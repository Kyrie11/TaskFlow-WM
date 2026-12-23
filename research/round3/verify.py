import sys,csv,json
from pathlib import Path
import pandas as pd,numpy as np
root,out=map(Path,sys.argv[1:])
df=pd.read_csv(out/'means.csv');worst=0;n=0
for r in df.to_dict('records'):
 f=root/r['stage']/'seed_17'/r['model']/r['split']/'metrics.json'
 for k,d in json.loads(f.read_text())['groups']['all'].items():
  if not isinstance(d,dict):continue
  if not np.isfinite(r[k]):raise ValueError((f,k,r[k]))
  worst=max(abs(d['mean']-r[k]),worst);n+=1
print('metrics checked:',n,'max absolute error',worst)
assert worst<1e-8
