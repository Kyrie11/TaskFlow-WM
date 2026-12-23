import unittest
import numpy as np
from taskflow.geometry_v13 import Registry,gaps
from taskflow.pointer_probe import masked
from taskflow.profile_v13 import exact_toy,projection_checks,same_prefix
from taskflow.synthetic import item

class Probe(unittest.TestCase):
    def test_crossing_successor(self):
        g=Registry({10:[[-40,0],[-10,0]],11:[[-10,0],[0,0],[30,0]],20:[[0,-40],[0,40]],21:[[0,-40,4],[0,40,4]]},{10:[11],11:[10]})
        ego=g.starts(np.array([-20.,0.,0.]));actor=[(20,20)]
        self.assertFalse(g.candidates(g.expand(ego,0),g.expand(actor)))
        a,b=g.expand(ego),g.expand(actor)
        p=g.candidates(a,b);self.assertEqual(list(p),[(11,20,0)])
        self.assertEqual(list(p),list(g.candidates(b,a)))
        self.assertEqual(p[11,20,0]['ego_s'],20.)
        self.assertFalse(g.candidates(a,g.expand([(21,20)])))
    def test_gap(self):
        cars=[(9,0,0,4,2),(7,10,0,4,2),(2,5,0,4,2)]
        old=gaps(8,cars,2)
        self.assertEqual(old[(8,9,7)],(2.,8.))
        self.assertEqual(old,gaps(8,cars[::-1],2))
        self.assertNotIn((8,9,7),gaps(8,cars+[(1,6,0,4,2)],2))
        self.assertIn((8,9,7),old)
    def test_mask(self):
        p=masked(np.array([[1e6,-3,1],[1,-5,0]]),np.array([[False,True,True],[False,False,True]]))
        self.assertEqual(p[0,0],0.);self.assertEqual(p[1,2],1.);np.testing.assert_allclose(p.sum(1),1.)
    def test_matched(self):
        exact_toy(item(200018),1018)
        projection_checks()
        self.assertLess(same_prefix()['end_velocity_difference'],-1)


class Support(unittest.TestCase):
    def test_reject(self):
        from taskflow.v4_linear import demo,finite_alignment,fit
        self.assertIsNone(demo()['weak_direction'])
        self.assertEqual(finite_alignment([(None,np.array([3.]),1)]),(None,0))
        a=np.zeros((300,2))
        with self.assertRaises(ValueError):fit(a,a,a,[0]*300)
        m=fit(a,a,a,range(300))
        self.assertEqual(m['rank'],0)

if __name__=='__main__':unittest.main()
