import unittest
import torch
from taskflow.features import features
from taskflow.modes import V13_MODES,V2C_MODES
from taskflow.model import WorldModel,train_loss,rollout
from test_v11 import batch

class Integration(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
    def test_factorization(self):
        b=batch();f=lambda m:features(b['x'][:,10],b['valid'][:,10],b,m)
        torch.testing.assert_close(f('v13_generic')+f('v13_typed')-f('v13_mask'),f('v13_no_self'))
        torch.testing.assert_close(f('v13_no_self')[:,1:],f('v11_exposure')[:,1:])
        self.assertEqual(float(f('v13_no_self')[:,0,32:].abs().max()),0.)
        self.assertEqual(float(f('v13_ego_only')[:,1:,32:].abs().max()),0.)
    def test_gradient_and_information_clock(self):
        b=batch();u=torch.zeros(1,3,2);z=u.clone();z[...,0]=2
        for mode in V13_MODES+V2C_MODES:
            with self.subTest(mode=mode):
                m=WorldModel(mode,32)
                loss,_=train_loss(m,b,10,3,'measurement' if mode=='v13_velocity_init' else 'robust')
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                if mode=='v13_residual':self.assertIsNotNone(m.raw_R.grad)
                r=rollout(m,b,10,3,ego_actions=u);q=rollout(m,b,10,3,ego_actions=z)
                torch.testing.assert_close(r['x'][:,0,1:],q['x'][:,0,1:])
                future=dict(b,x=b['x'].clone());future['x'][:,11:]+=5
                torch.testing.assert_close(r['x'],rollout(m,future,10,3,ego_actions=u)['x'])
                if mode.startswith('v2c_'):self.assertFalse(m.task_bounds)
