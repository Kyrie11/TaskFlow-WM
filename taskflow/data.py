import json, hashlib
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset

def stable_hash(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:16],16)

def split_for(sid,source,layout,holdout):
    ood=holdout!='none' and layout==holdout
    if source=='training':
        if ood: return None
        return 'val' if stable_hash(sid)%10==0 else 'train'
    return 'test_ood' if ood else 'test_id'

class Writer:
    def __init__(self,root,shard_size=128):
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True)
        if (self.root/'manifest.json').exists():
            raise FileExistsError('Manifest exists; choose a fresh output directory')
        self.shard_size=shard_size; self.buffers={}; self.shards={}
    def add(self,split,item):
        b=self.buffers.setdefault(split,[]); b.append(item)
        if len(b)>=self.shard_size:self.flush(split)
    def flush(self,split):
        b=self.buffers.get(split,[])
        if not b:return
        items=self.shards.setdefault(split,[])
        path=self.root/split/f'{len(items):06d}'; path.mkdir(parents=True,exist_ok=False)
        for k in b[0]:
            np.save(path/(k+'.npy'),np.stack([x[k] for x in b]),allow_pickle=False)
        items.append({'path':str(path.relative_to(self.root)),'n':len(b)})
        b.clear()
    def close(self,metadata):
        for s in self.buffers:self.flush(s)
        manifest={'schema':1,'splits':self.shards,**metadata}
        (self.root/'manifest.json').write_text(json.dumps(manifest,indent=2))
        return manifest

class Scenes(Dataset):
    def __init__(self,root,split):
        self.root=Path(root); self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest['schema']!=1:raise ValueError('Unsupported schema')
        self.index=[]; self.paths=[]
        for i,s in enumerate(self.manifest['splits'].get(split,[])):
            self.paths.append(self.root/s['path'])
            self.index.extend((i,j) for j in range(s['n']))
        # V11 training has 31 shards. Avoid repeated mmap open/close on
        # uniformly shuffled indices. Bound by worker descriptor budget.
        import os
        self.capacity=max(1,int(os.environ.get('TFWM_MMAP_SHARDS','32')))
        self.cache={}
        if not self.index:raise ValueError(f'Empty/missing split {split}')
    def __len__(self):return len(self.index)
    def __getitem__(self,i):
        p,j=self.index[i]
        if p not in self.cache:
            # bounded per-worker mmap LRU, no pickle
            if len(self.cache)>=self.capacity:self.cache.pop(next(iter(self.cache)))
            self.cache[p]={f.stem:np.load(f,mmap_mode='r',allow_pickle=False) for f in self.paths[p].glob('*.npy')}
        d=self.cache.pop(p);self.cache[p]=d
        return {k:str(v[j]) if k in ('sid','layout') else np.array(v[j],copy=True) for k,v in d.items()}
