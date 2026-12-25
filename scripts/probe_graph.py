"""Evaluate retrieval on raw WOMD training data without touching held-out validation.
No gradient updates. Compare within fixed full-map tracks and fixed clock."""
import sys,json,random,argparse
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from taskflow.geometry_v13 import Registry

def examine(s,item,c,export,group=None,pathcheck=None):
    from taskflow.prepare import rotate
    idx=np.where(item['valid'][10])[0]
    ego=s.tracks[s.sdc_track_index].states[10];origin=np.array([ego.center_x,ego.center_y])
    x=item['x'][10,idx].astype(float);x[:,:2]=rotate(x[:,:2],-ego.heading)+origin;x[:,2]+=ego.heading
    reg=Registry.scenario(s)
    starts=[reg.starts(row) for row in x]
    by_kind={k:[reg.expand(a[:top],depth=depth) for a in starts] for k,top,depth in [('current',1,0),('successor',1,4),('broad',3,4)]}
    distance=[reg.expand_distance(a) for a in starts]
    by_kind['distance']=[r[0] for r in distance]
    c.update(distance_queries=len(distance),distance_truncated=sum(int(r[1]) for r in distance))
    crop=item['conflict_lane_ids'][item['conflict_mask']];cp=item['conflicts'][item['conflict_mask']]
    c.update(scenes=1,agents=len(x)-1,missing_lane=sum(not z for z in starts[1:]))
    for i in range(1,len(x)):
        candidates={k:reg.candidates(q[0],q[i]) for k,q in by_kind.items()}
        if pathcheck is not None:
            from tf16.pathcheck import tally
            tally(item,idx,i,candidates,origin,ego.heading,pathcheck)
        for k,q in candidates.items():c[k+'_agents']+=int(bool(q));c[k+'_hits']+=len(q)
        q=candidates['broad'];c['broad_moving_agents']+=int(bool(q) and x[i,3]>1 and x[0,3]>1)
        retained=[];keys=[]
        for key,h in q.items():
            pt=rotate(h['point']-origin,ego.heading)
            found=((crop==key[:2]).all(1)&(np.linalg.norm(cp-pt,axis=1)<2)).any()
            c['reference_hits']+=1;c['reference_retained']+=int(found);retained.append(bool(found))
            keys.append(dict(id=key,ego_s=h['ego_s'],agent_s=h['actor_s'],ego_path=h['ego_path'],agent_path=h['actor_path'],in_crop=bool(found)))
        c['reference_agents_with_any_retained']+=int(any(retained))
        if export is not None:
            extra=[]
            for key,h in candidates['distance'].items():
                pt=rotate(h['point']-origin,ego.heading)
                found=((crop==key[:2]).all(1)&(np.linalg.norm(cp-pt,axis=1)<2)).any()
                extra.append(dict(id=key,ego_s=h['ego_s'],agent_s=h['actor_s'],ego_path=h['ego_path'],agent_path=h['actor_path'],in_crop=bool(found)))
            export.write(json.dumps(dict(scenario_id=s.scenario_id,track=int(item['ids'][idx[i]]),group=group,top_lane_ids=[j for j,_ in starts[i]],ranked=keys,distance_ranked=extra,distance_truncated=distance[0][1] or distance[i][1],variants={k:list(q) for k,q in candidates.items() if k in ('current','successor')}))+'\n')
    reg.intersections.cache_clear()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True)
    p.add_argument('--records',type=int,default=500);p.add_argument('--seed',type=int,default=17);p.add_argument('--export',action='store_true')
    p.add_argument("--pathcheck",action="store_true")
    weak=defaultdict(Counter)
    a=p.parse_args();assert a.records>0
    from taskflow.prepare import records,convert
    from taskflow.data import split_for
    from waymo_open_dataset.protos import scenario_pb2
    paths=sorted(str(f) for f in Path(a.root).rglob('*') if f.is_file() and ('tfrecord' in f.name or '.record' in f.name) and ('training' in f.name or 'training' in f.parts) and 'training_20s' not in str(f) and 'interactive' not in str(f))
    if not paths:raise ValueError('training TFRecords missing')
    random.Random(a.seed).shuffle(paths);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    table=defaultdict(Counter);seen=set();n=0;skip=Counter()
    export=(out/'local_candidates.ndjson').open('x') if a.export else None
    try:
        for path in paths:
            for raw in records(path):
                if n>=a.records:break
                n+=1;s=scenario_pb2.Scenario();s.ParseFromString(raw)
                if s.scenario_id in seen:skip['duplicate']+=1;continue
                seen.add(s.scenario_id);item,why=convert(s,32,512,64,'agent')
                if why:skip[why]+=1;continue
                group=split_for(s.scenario_id,'training',str(item['layout']),'junction') or 'withheld_junction_diagnostic_only'
                examine(s,item,table[group],export,group,weak[group] if a.pathcheck else None)
                if n%50==0:print(n,dict(table),flush=True)
            if n>=a.records:break
    finally:
        if export:export.close()
    if not table:raise RuntimeError('No eligible scenarios')
    if a.export:
        # Send only this ID-only sheet to annotators. Sampling by track/scene
        # does not depend on any hit, distance, role or future outcome.
        with (out/'local_candidates.ndjson').open() as rows,(out/'blind.ndjson').open('x') as blind:
            for line in rows:
                r=json.loads(line)
                blind.write(json.dumps(dict(scenario_id=r['scenario_id'],track=r['track'],stratum='unspecified',acceptable=None))+'\n')
    for g,row in table.items():
        for k in ('current_agents','successor_agents','broad_agents','reference_retained','reference_hits'):
            row.setdefault(k,0)
        row['reference_keep_rate']=row['reference_retained']/row['reference_hits'] if row['reference_hits'] else None
        row['distance_truncation_rate']=row['distance_truncated']/row['distance_queries']
    result=dict(raw=n,seed=a.seed,ignored=skip,groups=table,warning='Centerline retrieval sensitivity. Broad reference is not truth. No role, lane or crossing accuracy inferred.')
    if a.pathcheck:
        result.update(observed_xy=weak,xy_warning='8s realized moving path crossings, tolerance 3m; different heights possible. No negatives, role truth or independent labels.')
    (out/'graph.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
