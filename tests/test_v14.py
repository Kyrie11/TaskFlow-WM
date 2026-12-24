import unittest
from types import SimpleNamespace as NS
import numpy as np
import torch
from taskflow.model import WorldModel,rollout,train_loss
from taskflow.modes import V14_MODES,V2D_MODES
from taskflow.v14 import initial,local_features,basis
from taskflow.fast_eval import serial,batches,sample_batch
from taskflow.synthetic import item
from taskflow.profile_v13 import matched_pair
from test_v11 import batch

class V14(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(23)
    def test_controls(self):
        b=batch()
        for name in V14_MODES+V2D_MODES:
            with self.subTest(mode=name):
                m=WorldModel(name,32);loss,_=train_loss(m,b,10,3)
                loss.backward()
                self.assertFalse(m.task_bounds)
                self.assertTrue(torch.isfinite(loss))
                for p in m.parameters():
                    if p.grad is not None:self.assertTrue(torch.isfinite(p.grad).all())
                if name in ('v14_linear','v14_quadratic'):self.assertGreater(m.coef.weight.grad.abs().sum(),0)
                a=torch.zeros(1,3,2);u=a.clone();u[...,0]=-2
                x=rollout(m,b,10,3,ego_actions=a)['x']
                y=rollout(m,b,10,3,ego_actions=u)['x']
                torch.testing.assert_close(x[:,0,1:],y[:,0,1:])
                c=dict(b,x=b['x'].clone());c['x'][:,11:]=999
                torch.testing.assert_close(x,rollout(m,c,10,3,ego_actions=a)['x'])
                torch.testing.assert_close(initial(b,10,name)[:,0],b['x'][:,10,0])
    def test_delay_buffer(self):
        b=batch();a=WorldModel('v14_front_lag3',32);off=WorldModel('v14_surface_off',32)
        torch.nn.init.constant_(a.coef.bias,.8)
        off.load_state_dict(a.state_dict())
        u=torch.zeros((1,8,2));u[...,0]=-2
        x=rollout(a,b,10,8,ego_actions=u)['x']
        y=rollout(off,b,10,8,ego_actions=u)['x']
        torch.testing.assert_close(x[:,:3],y[:,:3])
        self.assertGreater(float((x-y).abs().max().detach()),1e-5)
        torch.testing.assert_close(x,rollout(a,b,10,8,ego_actions=u)['x'])
    def test_routes(self):
        b=batch();x=b['x'][:,10];mask=b['valid'][:,10]
        f=lambda k:local_features(x,mask,b,k)[...,32:]
        self.assertEqual(f('front')[...,15].nonzero().tolist(),[[0,1]])
        torch.testing.assert_close(f('permuted').sort(1).values,f('local').sort(1).values)
        self.assertEqual(float(basis(f('local'),'surface_off').abs().max()),0.)
        m=WorldModel('v14_front',32).eval();n=WorldModel('v13_velocity_init',32).eval()
        n.load_state_dict(m.state_dict())
        r=[rollout(q,b,10,1)['mu'] for q in (m,n)]
        torch.testing.assert_close(r[0][:,:,2:],r[1][:,:,2:])
    def test_fast_both(self):
        ds=[item(200017+i) for i in range(3)]
        for matched,mode in [(False,'v14_local'),(True,'v2d_persistent')]:
            m=WorldModel(mode,32).eval()
            a=NS(scene_batch=2,max_scenes=3,samples=2,horizon=20 if matched else 4,matched=matched,profile_suite=False,seed=17)
            profiles=list(zip('AB',matched_pair() if matched else [-2.,2.]))
            with torch.no_grad():
                sets=[list(fn(m,ds,a,'cpu',torch.Generator().manual_seed(17),profiles)) for fn in [serial,batches]]
            self.assertEqual(len(sets[0]),len(sets[1]))
            for left,right in zip(*sets):
                for old,new in zip(left[1],right[1]):
                    self.assertEqual(old[0],new[0]);np.testing.assert_array_equal(old[1],new[1])
                    np.testing.assert_allclose(old[2],new[2],atol=2e-5,rtol=1e-5)
    def test_fast_factual(self):
        m=WorldModel('v13_velocity_init',32).eval();b=batch();noise=torch.randn(4,1,5,8,2)
        with torch.no_grad():
            base=torch.stack([rollout(m,b,10,5,noise=u)['x'] for u in noise])
            torch.testing.assert_close(base,sample_batch(m,b,5,noise),atol=1e-5,rtol=1e-5)
