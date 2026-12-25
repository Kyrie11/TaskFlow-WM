"""WOMD-only task probe. No generated trajectories. Future proxies are separately
stored, and never used by online modes. Track slots are frozen within a scenario.
"""
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
from .common import loader,move,manifest_hash,dump
from .data import Scenes

GROUPS=('uncertain','same_front','replacement','reacquired','loss_or_entry','lane_id_change','stable_open','missing')
def check_source(path):
    m=json.loads((Path(path)/'manifest.json').read_text())
    if m.get('dataset')!='WOMD Scenario' or m['anchor']!=10 or m['dt']!=.1:raise ValueError('Requires real WOMD Scenario at 10 Hz, anchor 10')
    if m['config'].get('map_policy')!='agent':raise ValueError('Need agent-aware map, lane_s and IDs')
    return m

def candidates(x,mask):
    """History-only feasible track slots, including those on nearby lanes."""
    d=x[:,None,:,:2]-x[:,:,None,:2]
    yaw=x[:,:,2,None]
    u=d[...,0]*yaw.cos()+d[...,1]*yaw.sin()
    v=-d[...,0]*yaw.sin()+d[...,1]*yaw.cos()
    aligned=(yaw-x[:,None,:,2]).cos()>.5
    ok=mask[:,None,:]&mask[:,:,None]&aligned&(u>0)&(u<65)&(v.abs()<6)
    return ok,u.abs()+3*v.abs()

def classify(lane,front,visible,hold=3):
    """Arrays B,T,N. front=0 if no resolved leader within range, -1 unknown.
    Restrict replacement to a continuously observed focal and tracked old/new
    leaders on one lane segment. Group is only for evaluation, not conditioning.
    """
    B,T,N=lane.shape
    anchor=front[:,10]; ln=lane[:,10]
    out=torch.zeros_like(anchor)
    stable_lane=(lane[:,8:31]==ln[:,None]).all(1)&(ln>=0)
    prefix=(front[:,8:11]==anchor[:,None]).all(1)&(anchor>=0)
    observed=visible[:,8:31].all(1)
    all_ids=(lane[:,8:31]>=0).all(1)
    lane_change=(lane[:,11:31]!=ln[:,None]).unfold(1,hold,1).all(-1).any(1)
    out[observed&all_ids&lane_change]=5
    post=front[:,11:31]
    clean=observed&stable_lane&prefix
    kept=(post==anchor[:,None]).all(1)
    out[clean&kept&(anchor==0)]=6
    old_obs=observed.gather(1,(anchor-1).clamp_min(0))
    out[clean&kept&(anchor>0)&old_obs]=1
    runs=post.unfold(1,hold,1)
    constant=(runs==runs[...,0:1]).all(-1)
    alt=runs[...,0]
    seen=observed[:,None,:].expand(-1,alt.size(1),-1).gather(2,(alt-1).clamp_min(0))
    switched=(constant&(alt>0)&(alt!=anchor[:,None])&seen).any(1)
    released=(constant&(alt==0)).any(1)
    out[clean&(((anchor>0)&old_obs&released)|((anchor==0)&switched))]=4
    out[clean&(anchor>0)&old_obs&switched]=2
    end_same=(post[:,-hold:]==anchor[:,None]).all(1)
    out[clean&(anchor>0)&old_obs&(switched|released)&end_same]=3
    out[~observed|((anchor>0)&~old_obs)]=7
    out[:,0]=0
    return out

def teacher(lane,front,visible,ok):
    """Post-window geometry proxy. No future continuous quantities are exported."""
    n=front.size(-1)
    last=front[:,31:41]
    same=lane[:,31:41]==lane[:,10:11]
    f=last.masked_fill(~same,-1)
    # Pad a bin for missing values; neither absence nor an unknown is a track.
    votes=torch.zeros((*ok.shape[:2],n+2),device=ok.device,dtype=torch.long)
    indices=(f+1).transpose(1,2)
    votes.scatter_add_(2,indices,torch.ones_like(indices))
    count,target=votes[...,1:].max(-1)
    support=torch.cat((torch.ones_like(ok[...,:1]),ok),-1)
    allowed=support.gather(2,target.unsqueeze(-1)).squeeze(-1)
    good=(count>=8)&(lane[:,10]>=0)&visible[:,10]&allowed
    orig=front[:,10]
    # A vanishing original leader must not imply a free lane.
    observed=visible[:,31:41].sum(1)>=8
    good=good&((orig<=0)|observed.gather(1,(orig-1).clamp_min(0)))
    good[:,0]=False
    return torch.where(good,target,-1)

@torch.no_grad()
def annotate(b):
    X=b['x'];valid=b['valid'];B,T,N=X.shape[:3]
    if T<41:raise ValueError('41 frames required')
    lid=[];fid=[];role=[]
    for pos in range(0,41,4):
        h=min(41-pos,4)
        items={k:v.repeat_interleave(h,0) for k,v in b.items() if k in ('lanes','lane_ids','lane_mask','lane_s','size','ids','conflicts','conflict_mask','conflict_lane_ids')}
        x=X[:,pos:pos+h].flatten(0,1);mask=valid[:,pos:pos+h].flatten(0,1)
        from .features_v11 import context
        from .exposure_v12 import shared_zone
        _,g,e=context(x,mask,items,'v11_exposure',return_meta=True)
        _,shared,_=shared_zone(x,mask,items,g)
        role.append((shared.long()+2*e[...,13].long()).reshape(B,h,N))
        lane=g['lane_id'];f=g['front_index']
        lead=torch.where(g['front_mask']&(g['front_gap']<=60),f+1,0)
        lead=lead.masked_fill(lane<0,-1)
        lid.append(lane.reshape(B,h,N));fid.append(lead.reshape(B,h,N))
    lane=torch.cat(lid,1);front=torch.cat(fid,1);role=torch.cat(role,1)
    ok,cost=candidates(X[:,10],valid[:,10])
    y=teacher(lane,front,valid,ok)
    group=classify(lane,front,valid)
    g5=classify(lane,front,valid,5)
    order=cost.masked_fill(~ok,1e5).argsort(-1)
    order=torch.where(ok.gather(2,order),order+1,0)
    return dict(target=y,group=group,group5=g5,series=front[:,:31],ever_shared=(role[:,10:30]%2==1).any(1),ever_old=(role[:,10:30]>=2).any(1),role=role[:,10],anchor=front[:,10],lane=lane[:,10],candidates=order,
                ids=b['ids'],active=valid[:,10],speed=X[:,10,:,3],dv=X[:,30,0,3]-X[:,10,0,3])

def adjust(arr,labels,seed):
    # Null=0; actor slot+1 everywhere. Negative controls use only admissible candidates.
    ids=arr['ids'];Y=arr['target'];C=arr['candidates']
    if labels is not None:
        Y.fill(-1)
        for i,sid in enumerate(arr['sid']):
            for j in range(1,ids.shape[1]):
                if not arr['active'][i,j]:continue
                key=(str(sid),int(ids[i,j]))
                if key not in labels:continue
                target=labels[key]
                if target=='open':Y[i,j]=0
                elif target not in ('','unknown'):
                    hits=np.flatnonzero(ids[i]==int(target))
                    if len(hits)==1 and (hits[0]+1) in C[i,j]:Y[i,j]=hits[0]+1
    a=arr['anchor'];nc=(C>0).sum(-1)
    wrong=np.where((C[...,0]==Y),C[...,1],C[...,0])
    arr['wrong']=np.where((Y>0)&(nc>=2),wrong,Y)
    # Shuffle the rank/type within the split, matching initial front availability,
    # speed bin, and exactly the number of admissible candidates.
    rng=np.random.default_rng(seed)
    rank=np.where(Y>0,(C==Y[...,None]).argmax(-1)+1,0)
    strata=nc*12+(a>0)*4+np.digitize(arr['speed'],[1,6,14])
    shuffled=Y.copy()
    for k in np.unique(strata[Y>=0]):
        rows=np.where((Y>=0)&(strata==k))
        code=rng.permutation(rank[rows])
        shuffled[rows]=np.where(code==0,0,C[rows[0],rows[1],np.maximum(0,code-1)])
    arr['shuffle']=shuffled
    arr['compete']=(Y>0)&(nc>=2)

def load_labels(path):
    if path is None:return None
    d={}
    with open(path,newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            key=(r['sid'],int(r['focal_track']))
            if key in d:raise ValueError(f'Duplicate {key}')
            d[key]=r['reviewed_ref'].strip()
    return d

def run(a):
    m=check_source(a.data);labels=load_labels(a.labels)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    meta=dict(data_sha=manifest_hash(a.data),source='post_window_proxy' if labels is None else 'reviewed',label_sha=hashlib.sha256(Path(a.labels).read_bytes()).hexdigest() if labels is not None else None,
              splits={},time=dict(history=[0,10],score=[11,30],proxy=[31,40]))
    seen=set()
    with (out/'review_local.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['split','sid','focal_track','reviewed_ref'])
        for split in m['splits']:
            if not m['splits'][split]:continue
            chunks=[]
            for batch in loader(a.data,split,a.batch,a.workers):
                z=annotate(move(batch,a.device))
                chunks.append(dict(sid=np.asarray(batch['sid']),**{k:v.cpu().numpy() for k,v in z.items()}))
            arr={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
            if len(set(arr['sid']))!=len(arr['sid']) or seen.intersection(arr['sid']):raise ValueError('overlapping scenario IDs')
            seen.update(arr['sid'])
            for idx,active in zip(arr['ids'],arr['active']):
                if (idx[active]<0).any() or len(np.unique(idx[active]))!=active.sum():raise ValueError('Track IDs must be unique and nonnegative')
            A=arr['active'].copy();A[:,0]=False
            for i,j in zip(*np.where(A)):w.writerow([split,arr['sid'][i],int(arr['ids'][i,j]),''])
            adjust(arr,labels,17)
            y=arr['target'];covered=y>=0
            fields={'active':A,'assigned':covered,'compete':arr['compete'],'open':y==0,'lead':y>0,
                    'ego_lead':(y==1),'shuffled_changed':y!=arr['shuffle'],'shared_point':arr['role']%2==1,
                    'ever_shared':arr['ever_shared'],'ever_old':arr['ever_old'],'old_role':arr['role']>=2,'initial_ego_front':arr['anchor']==1}
            for mode in ('group','group5'):
                fields.update({mode+'_'+name:arr[mode]==i for i,name in enumerate(GROUPS)})
            meta['splits'][split]={k:dict(actors=int((v&A).sum()),scenes=int((v&A).any(1).sum()),assigned=int((v&covered&A).sum())) for k,v in fields.items()}
            np.savez_compressed(out/(split+'.npz'),**arr)
            print(split,meta['splits'][split]['assigned'],flush=True)
    digest=hashlib.sha256()
    for p in sorted(out.glob('*.npz')):digest.update(hashlib.sha256(p.read_bytes()).digest())
    meta['index_hash']=digest.hexdigest()
    dump(out/'cohort.json',meta)

class Joined(Scenes):
    """Labels are severed from decision inputs by the experiment runner."""
    def __init__(self,data,split,index,latent=None):
        super().__init__(data,split)
        root=Path(index)
        meta=json.loads((root/'cohort.json').read_text())
        if meta['data_sha']!=manifest_hash(data):raise ValueError('Wrong cohort')
        with np.load(root/(split+'.npz'),allow_pickle=False) as z:
            self.aux={k:z[k] for k in z.files if k not in ('speed','active','lane','candidates','series')}
        if latent:
            h=json.loads((Path(latent)/'discovery.json').read_text())
            if h['index_hash']!=meta['index_hash'] or h['data_sha']!=meta['data_sha']:raise ValueError('Wrong filter')
            with np.load(Path(latent)/(split+'.npz'),allow_pickle=False) as q:
                if not np.array_equal(q['sid'],self.aux['sid']) or not np.array_equal(q['ids'],self.aux['ids']):raise ValueError('Filter order changed')
                self.aux['prior']=q['prior']
    def __getitem__(self,i):
        b=super().__getitem__(i)
        if b['sid']!=self.aux['sid'][i] or not np.array_equal(b['ids'],self.aux['ids'][i]):raise ValueError('Index order changed')
        b.update({'q_'+k:v[i] for k,v in self.aux.items() if k not in ('sid','ids')})
        return b

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--labels')
    p.add_argument('--device',default='cpu');p.add_argument('--workers',type=int,default=2);p.add_argument('--batch',type=int,default=16)
    run(p.parse_args())
