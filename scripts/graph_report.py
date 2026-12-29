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

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--candidates',required=True,type=Path)
    p.add_argument('--labels',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--k',type=int,default=8)
    a=p.parse_args()
    status={'status':'unscored','reason':'independent labels absent or all unknown','k':a.k}
    if a.k<1:p.error("--k must be positive")
    status.update(candidates_present=a.candidates.is_file(),labels_present=bool(a.labels and a.labels.is_file()))
    if a.labels and a.labels.is_file():
        labels=keyed(a.labels)
        if any(r["acceptable"] is not None for r in labels.values()):
            rows=keyed(a.candidates)
            if not set(rows).intersection(labels):raise ValueError("No common keys, check cohort")
            status=compare(rows,labels,a.k)
            status["status"]="scored"
            status["top1"]=compare(rows,labels,1)["variants"] if a.k!=1 else status["variants"]
    raw=json.dumps(status,indent=2,allow_nan=False)
    if a.out:
        if a.out.resolve() in (a.candidates.resolve(),a.labels.resolve() if a.labels else None):raise ValueError("Use a distinct output file")
        a.out.parent.mkdir(parents=True,exist_ok=True)
        if status['status']=='unscored' and a.out.exists():
            try:old=json.loads(a.out.read_text())
            except ValueError:old={}
            if old.get("status")=="scored":
                print("No new labels, preserving previously scored output",file=sys.stderr)
                print(raw);return
        tmp=a.out.with_suffix(".tmp")
        tmp.write_text(raw);tmp.replace(a.out)
    print(raw)
if __name__=='__main__':main()
