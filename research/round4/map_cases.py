"""Controlled analytic centerline cases, with known construction and omitted classes.
The denominator for shallow intersections deliberately includes acute crossings.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from taskflow.geometry_v13 import Registry

def probe(n=200):
    rng=np.random.default_rng(17);rows={}
    for tag in ('direct','one_exit','fork','bridge','shallow','missing_exit','five_exits'):
        keys=['current','successor','broad','distance'];hit=np.zeros(4);any_hit=np.zeros(4)
        for _ in range(n):
            a=rng.uniform(-np.pi,np.pi);ang=np.deg2rad(rng.uniform(8,19) if tag=='shallow' else rng.uniform(50,130))
            xy=rng.uniform(-100,100,2)
            u=np.array([np.cos(a),np.sin(a)]);v=np.array([np.cos(a+ang),np.sin(a+ang)])
            def line(d,b,e,z=0,off=0):
                return [np.r_[xy+t*d+off*np.array([-d[1],d[0]]),z] for t in (b,e)]
            lanes={20:line(v,-55,40,4 if tag=='bridge' else 0)}
            exits={}
            if tag=='five_exits':
                for i in range(5):
                    lanes[5+i]=line(u,-55+i*9,-46+i*9);exits[5+i]=[6+i]
                lanes[10]=line(u,-10,40)
            elif tag in ('one_exit','missing_exit','fork'):
                lanes.update({9:line(u,-55,-12),10:line(u,-12,40)})
                if tag!='missing_exit':exits[9]=[10]
                if tag=='fork':lanes[8]=line(u,-55,-12,off=.75)
            else:lanes[10]=line(u,-55,40)
            r=Registry(lanes,exits)
            xe=np.r_[xy-u*52+(.7 if tag=='fork' else 0)*np.array([-u[1],u[0]]),a];xa=np.r_[xy-v*37,a+ang]
            for j,(k,dep) in enumerate([(1,0),(1,4),(3,4)]):
                h=r.candidates(r.expand(r.starts(xe,k),dep),r.expand(r.starts(xa,k),dep))
                hit[j]+=int((10,20,0) in list(h)[:8]);any_hit[j]+=bool(h)
            se,te=r.expand_distance(r.starts(xe));sa,ta=r.expand_distance(r.starts(xa))
            assert not te and not ta
            h=r.candidates(se,sa)
            hit[3]+=int((10,20,0) in list(h)[:8]);any_hit[3]+=bool(h)
            r.intersections.cache_clear()
        rows[tag]=dict(n=n,positive=tag!='bridge',**dict(zip(keys,((hit if tag!='bridge' else any_hit)/n).tolist())))
    return rows
if __name__=='__main__':print(json.dumps(probe(),indent=2))
