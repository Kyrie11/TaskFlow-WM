import unittest
import numpy as np
import torch
from types import SimpleNamespace as NS
from taskflow.synthetic import item
from taskflow.features_v11 import context,geometry
from taskflow.binding import birth,anchored
from taskflow.model import WorldModel,rollout,train_loss
from taskflow.map_v11 import build

def batch():
    d=item(7);return {k:torch.from_numpy(v)[None] if isinstance(v,np.ndarray) and v.dtype.kind not in 'US' else [str(v)] for k,v in d.items()}

class V11(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(17)
    def test_zero_exposure(self):
        b=batch();x=b['x'][:,10].clone();x[:,0,4:6]=0;v=b['valid'][:,10];_,_,e=context(x,v,b,'v11_exposure',return_meta=True)
        ix=[0,1,2,3,4,5,8,9,10,11,12,14];torch.testing.assert_close(e[...,ix],torch.zeros_like(e[...,ix]),atol=1e-5,rtol=0)
    def test_v11_rigid(self):
        b=batch();x=b['x'][:,10].clone();v=b['valid'][:,10];f=context(x,v,b,'v11_exposure');a=.5;R=torch.tensor([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]],dtype=x.dtype);t=torch.tensor([10.,2.]);xx=x.clone();xx[...,:2]=x[...,:2]@R+t;xx[...,2]+=a;bb=dict(b,lanes=(b['lanes'].reshape(1,-1,2,2)@R+t).reshape_as(b['lanes']),conflicts=b['conflicts']@R+t)
        torch.testing.assert_close(f,context(xx,v,bb,'v11_exposure'),atol=2e-5,rtol=1e-4)
    def test_persistent_no_leak(self):
        b=batch();m=WorldModel('v2a_persistent',32);a=birth(b['x'][:,10],b['valid'][:,10],b);u=torch.zeros(1,4,2);v=u.clone();v[:,:,0]=2
        n=rollout(m,b,10,4,ego_actions=u);f=rollout(m,b,10,4,ego_actions=v)
        torch.testing.assert_close(n['x'][:,0,1:],f['x'][:,0,1:]);self.assertTrue(all(torch.equal(q['lane'],a['lane']) for q in n['binding']))
        bb=dict(b,x=b['x'].clone());bb['x'][:,11:,1:]=999
        torch.testing.assert_close(n['x'],rollout(m,bb,10,4,ego_actions=u)['x'])
    def test_binding_missing_and_reorder(self):
        b=batch();x=b['x'][:,10];v=b['valid'][:,10];a=birth(x,v,b);_,lo,hi,d=anchored(x,v,b,a)
        j=torch.arange(b['lanes'].shape[1]-1,-1,-1);bb=dict(b,lanes=b['lanes'][:,j],lane_ids=b['lane_ids'][:,j],lane_mask=b['lane_mask'][:,j]);_,l2,h2,d2=anchored(x,v,bb,a);torch.testing.assert_close(lo,l2);torch.testing.assert_close(hi,h2)
        bb['lane_mask']=torch.zeros_like(bb['lane_mask']);_,_,_,missing=anchored(x,v,bb,a);self.assertFalse(missing['resolved'].any());self.assertTrue(torch.equal(missing['lane'],a['lane']))
    def test_agent_map_crop(self):
        class F:
            def __init__(self,i,pts):self.id=i;self.lane=NS(polyline=[NS(x=x,y=y,z=0) for x,y in pts])
            def HasField(self,k):return k=='lane'
        s=NS(map_features=[F(1,[(x,0) for x in range(-100,105,5)]),F(2,[(x,50) for x in range(-100,105,5)])]);d=build(s,np.array([0.,0.]),0.,np.array([[0.,0.],[0.,50.]]),8,4);self.assertEqual(set(d['lane_ids'][d['lane_mask']]),{1,2});self.assertEqual(d['lane_s'].shape,(8,))
    def test_robust_grad_and_nominal(self):
        b=batch();m=WorldModel('v2a_persistent',32);loss,stats=train_loss(m,b,10,3);loss.backward();self.assertTrue(torch.isfinite(loss));self.assertTrue(0<=stats['reliable_proxy_fraction']<=1)
        r=rollout(m,b,10,3);self.assertTrue(torch.isfinite(r['x']).all());nom=torch.stack([d['nominal'] for d in r['binding']],1);ok=torch.stack([d['resolved'] for d in r['binding']],1);ok[:,:,0]=False
        self.assertTrue(((r['u']-nom).abs()[ok]<=torch.tensor([.60001,.01501])).all())
if __name__=='__main__':unittest.main()
