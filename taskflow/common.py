import json, random, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import Scenes
from .model import WorldModel

def setup(seed,device):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    return torch.device(device)

def loader(root,split,batch,workers,shuffle=False,seed=17):
    return DataLoader(Scenes(root,split),batch_size=batch,shuffle=shuffle,num_workers=workers,
        generator=torch.Generator().manual_seed(seed),pin_memory=torch.cuda.is_available())

def move(b,device):
    return {k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in b.items()}

def manifest_hash(root):
    return hashlib.sha256((Path(root)/'manifest.json').read_bytes()).hexdigest()

def load_model(path,device):
    # Only load checkpoints from your own training run.
    c=torch.load(path,map_location=device,weights_only=True)
    model=WorldModel(c['mode'],c['hidden']).to(device)
    model.load_state_dict(c['state']);model.eval()
    return model,c

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))
