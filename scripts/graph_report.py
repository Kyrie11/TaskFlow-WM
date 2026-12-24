"""Compare candidate generators on identical independent labels. No grading of roles or polygons."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_graph import keyed,score

def compare(rows,labels,k=8):
    if not labels: raise ValueError('No label rows')
    if any('variants' not in r for r in rows.values()): raise ValueError('Re-export with V14 probe_graph')
    out={}
    tags=['current','successor','broad','broad_in_crop']
    if rows and all('distance_ranked' in r for r in rows.values()):tags.extend(['distance','distance_in_crop'])
    for tag in tags:
        cohort={}
        for key,r in rows.items():
            hits=r['distance_ranked'] if tag.startswith('distance') else r['ranked']
            if tag in ('current','successor'):
                by_id={tuple(q['id']):q for q in hits}
                hits=[by_id[tuple(i)] for i in r['variants'][tag]]
            elif tag.endswith('_in_crop'):hits=[q for q in hits if q['in_crop']]
            cohort[key]={'ranked':hits}
        d=score(cohort,labels,k)
        for group,v in d['groups'].items():
            pos=v['positive_scenes'];limit=.95 if group=='all' else .90
            # Conservative necessary screen. Protect against degenerate bootstrap
            # intervals for perfect performance with very small cohorts.
            v['passes_point_screen_only']=bool(pos>=200 and d['missing_candidate_rows']==0 and v['scene_ci'][0]>=limit)
        out[tag]=d
    return dict(variants=out,warning='Centerline retrieval only. Unlabeled rows excluded. Broad-in-crop filters broad ordering, not model selection. No role or area assessment.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidates',required=True);p.add_argument('--labels',required=True)
    p.add_argument('--k',type=int,default=8);a=p.parse_args()
    print(json.dumps(compare(keyed(a.candidates),keyed(a.labels),a.k),indent=2))
