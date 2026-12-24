import unittest
import numpy as np
from taskflow.discovery_v2d import simulate,infer,train
from scripts.graph_report import compare
from research.round4.map_cases import probe
class Validation(unittest.TestCase):
    def test_discovery_clock(self):
        x,y,z=simulate(17,100);w,sd,p=train(x,y,'learn',12)
        self.assertTrue(.01<p<.12)
        a=infer(x,y,w,sd,p);y[:,7:]+=1
        q=infer(x,y,w,sd,p)
        np.testing.assert_allclose(a[0][:,:8],q[0][:,:8])
        np.testing.assert_allclose(a[1][:,:7],q[1][:,:7])
        np.testing.assert_allclose(a[2].sum(-1),1.)
        self.assertGreater(abs(a[2][:,6]-q[2][:,6]).max(),0.)
    def test_graph_screen(self):
        q=('ex',1);rows={q:dict(ranked=[dict(id=[4,5,0],in_crop=False)],variants=dict(current=[],successor=[[4,5,0]]))}
        labels={q:dict(acceptable=[[4,5,0]])}
        b=compare(rows,labels)['variants']
        self.assertEqual(b['current']['groups']['all']['scene_recall_at_k'],0.)
        self.assertEqual(b['broad']['groups']['all']['scene_recall_at_k'],1.)
        self.assertFalse(b['broad']['groups']['all']['passes_point_screen_only'])
        self.assertEqual(b['broad_in_crop']['groups']['all']['scene_recall_at_k'],0.)
    def test_maps(self):
        t=probe(5)
        self.assertEqual(t['fork']['broad'],1.)
        self.assertEqual(t['one_exit']['current'],0.)
        for mode in ['bridge','shallow','five_exits','missing_exit']:self.assertEqual(t[mode]['broad'],0.)
        self.assertEqual(t['five_exits']['distance'],1.)
        for mode in ['bridge','shallow','missing_exit']:self.assertEqual(t[mode]['distance'],0.)
    def test_dist_truncation_and_cycle(self):
        from taskflow.geometry_v13 import Registry
        r=Registry({i:[(i,0),(i+1,0)] for i in range(6)},{0:[1],1:[2,3],2:[3,1],3:[4],4:[5]})
        out,cut=r.expand_distance([(0,.5)],max_paths=3)
        self.assertTrue(cut)
        self.assertEqual(list(out),[0,1,2])
        out,cut=r.expand_distance([(0,.5)],limit=4)
        self.assertFalse(cut)
        self.assertNotIn(5,out)
        self.assertEqual(len(out[4]),2)
