import unittest
import torch
from test_v11 import batch
from taskflow.exposure_v12 import features,shared_zone
from taskflow.features_v11 import geometry
from taskflow.model import WorldModel,rollout,train_loss
from taskflow.control_probe import causal_state,inverse_measurement_target
from taskflow.physics import step

class V12(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2);torch.manual_seed(17)
 def crossing(self):
  b=batch();x=b['x'][:,10].clone();v=torch.zeros_like(b['valid'][:,10]);v[:,:2]=True
  x[:]=0;x[0,0,:]=torch.tensor([-5.,0.,0.,5.,1.,0.]);x[0,1,:]=torch.tensor([0.,-6.,torch.pi/2,5.,0.,0.]);b['lane_mask'][:]=False;b['lane_mask'][:,:2]=True;b['lanes'][0,:2]=torch.tensor([[-20.,0.,20.,0.],[0.,-20.,0.,20.]])
  b['lane_ids'][0,:2]=torch.tensor([10,20]);b['conflict_mask'][:]=False;b['conflict_mask'][0,:2]=True;b['conflicts'][0,:2]=torch.tensor([[0.,-4.],[0.,0.]])
  b['conflict_lane_ids']=torch.full((1,b['conflicts'].shape[1],2),-1,dtype=torch.long);b['conflict_lane_ids'][0,:2]=torch.tensor([[20,30],[10,20]])
  return b,x,v
 def test_shared_candidate_not_nearest(self):
  b,x,v=self.crossing();_,m=geometry(x,v,b);z,ok,d=shared_zone(x,v,b,m);self.assertTrue(ok[0,1]);self.assertEqual(int(m['zone_index'][0,1]),0);torch.testing.assert_close(z[0,1],torch.zeros(2))
  e,diag=features(x,v,b,'v12_exposure_pair',True);self.assertTrue(diag['time_valid'][0,1]);self.assertFalse(diag['legacy_role'][0,1]);self.assertNotEqual(float(e[0,1,8]),0)
 def test_temporal_zero_and_rigid(self):
  b,x,v=self.crossing();x[:,0,4:6]=0;e,d=features(x,v,b,'v12_exposure_temporal',True);torch.testing.assert_close(e[...,:11],torch.zeros_like(e[...,:11]),atol=1e-5,rtol=0)
  x[:,0,4]=1.;f=features(x,v,b,'v12_exposure_temporal');a=.7;R=torch.tensor([[torch.cos(torch.tensor(a)),torch.sin(torch.tensor(a))],[-torch.sin(torch.tensor(a)),torch.cos(torch.tensor(a))]]);t=torch.tensor([3.,7.]);xx=x.clone();xx[...,:2]=x[...,:2]@R+t;xx[...,2]+=a;bb=dict(b,lanes=(b['lanes'].reshape(1,-1,2,2)@R+t).reshape_as(b['lanes']),conflicts=b['conflicts']@R+t);torch.testing.assert_close(f,features(xx,v,bb,'v12_exposure_temporal'),atol=2e-5,rtol=1e-4)
 def test_control_fit(self):
  x=torch.tensor([[[0.,0.,0.,5.,.2,.01],[0.,0.,0.,.02,-.5,0.]]]);u=torch.tensor([[[.8,.02],[-.7,.01]]]);y=step(x,u);uu=inverse_measurement_target(x,y);q=step(x,uu);torch.testing.assert_close(q[...,3],y[...,3],atol=1e-5,rtol=0);torch.testing.assert_close(q[...,2],y[...,2],atol=1e-4,rtol=0)
  b=batch();q=causal_state(b['x'][:,6:11],b['valid'][:,6:11]);self.assertTrue(torch.isfinite(q).all())
 def test_new_modes_gradient_and_clock(self):
  b=batch();u=torch.zeros(1,3,2);a=u.clone();a[:,:,0]=2
  for mode in ('v12_exposure_pair','v12_exposure_temporal','v12_hybrid_temporal','v2b_feature_refresh','v2b_feature_persistent','v2b_bind_only','v2b_anchor_only'):
   m=WorldModel(mode,32);loss,_=train_loss(m,b,10,2);loss.backward();self.assertTrue(torch.isfinite(loss));r=rollout(m,b,10,3,ego_actions=u);s=rollout(m,b,10,3,ego_actions=a);torch.testing.assert_close(r['x'][:,0,1:],s['x'][:,0,1:]);
   if mode=='v2b_bind_only':self.assertTrue(all(torch.equal(q['lane'],r['binding'][0]['lane']) for q in r['binding']))
 def test_measurement_only(self):
  b=batch();m=WorldModel('v11_resource',32);loss,s=train_loss(m,b,10,2,'measurement');self.assertAlmostEqual(float(loss.detach()),s['motion']+.5*s['measurement_score'],places=5)
if __name__=='__main__':unittest.main()
