"""Tensor plumbing and probability identities. No traffic scenarios or labels
are generated for research; none of these checks measure performance."""
import unittest,itertools
import torch,numpy as np
from taskflow.episodes15 import annotate,adjust
from taskflow.oracle15 import prepare,build,REF,SURF,auxiliary,one,readout
from taskflow.model import train_loss
from taskflow.filter15 import infer,fit
from taskflow.experiment15 import score
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

class Check(unittest.TestCase):
    def test_recursion(self):
        # Exhaustive sum over a scalar Markov chain, including a change in key.
        X=np.ones((1,4,6));y=np.array([[0.,1.,0.,1.]])
        f=np.array([[1,1,2,2]]);D=(X,y,f,np.ones_like(f,bool))
        b=np.array([0.,0.,0.,1.,0.,0.])
        p,s,n=infer(D,'sticky80',b,1.,True)
        z=np.array(list(itertools.product((0,1),repeat=4)))
        w=np.prod(np.where(z[:,[0,2]]==z[:,[1,3]],.9,.1),axis=1)/4
        w*=np.exp(-.5*((z-y)**2).sum(1))/(2*np.pi)**2
        np.testing.assert_allclose(s[0],w@z/w.sum())
        np.testing.assert_allclose(n.sum(),-np.log(w.sum()))
        self.assertEqual(p[0,2],.5)
        y[0,1:]=40
        q,_,_=infer(D,'sticky80',b,1.)
        np.testing.assert_allclose(p[:,:2],q[:,:2])
        self.assertTrue(np.isfinite(fit(D,'sticky80',2)[0]).all())

    def test_codes(self):
        x=torch.zeros(1,4,6)
        z=readout(x,one(torch.tensor([[-1,0,1,4]]),x),'oracle')
        torch.testing.assert_close(z[0,:,:2],torch.tensor([[0.,0.],[1.,0.],[1.,1.],[1.,1.]]))
        arr=dict(ids=np.arange(4)[None],target=np.array([[-1,0,2,1]]),speed=np.zeros((1,4)),
                 candidates=np.tile(np.array([1,2,0,0]),(1,4,1)),anchor=np.ones((1,4)))
        adjust(arr,None,17)
        self.assertEqual(arr['wrong'].tolist(),[[-1,0,1,2]])

    def test_null_operators(self):
        # Empty geometry, no traffic pattern, values not scored as evidence.
        z=torch.zeros
        b=dict(x=z(2,41,3,6),valid=torch.ones(2,41,3,dtype=torch.bool),ids=torch.arange(3).repeat(2,1),
               size=z(2,3,2),lanes=z(2,2,4),lane_ids=z(2,2).long(),lane_s=z(2,2),
               lane_mask=z(2,2).bool(),conflict_mask=z(2,2).bool(),conflict_lane_ids=z(2,2,2).long(),
               conflicts=z(2,2,2),sid=['a','b'])
        q=annotate(b)
        self.assertEqual(tuple(q['series'].shape),(2,31,3))
        self.assertTrue((q['target']==-1).all())
        b.update({'q_'+k:v for k,v in q.items()})
        b.update(q_wrong=q['target'],q_shuffle=q['target'],q_compete=q['target']>0,q_prior=z(2,3))
        for r,s in [(r,'off') for r in REF]+[('oracle',s) for s in SURF]:
            net=build(r,s,16,.005)
            inp,aux,lg=prepare(net,b)
            self.assertFalse(any(k.startswith('q_') for k in inp))
            loss,_=train_loss(net,inp,10,2,'measurement')
            if lg is not None:loss=loss+auxiliary(lg,aux['target'])
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
        net=build('online','linear',16).eval()
        ref=prepare(net,b)[0]['ref15']
        b['q_target'][:]=2;b['x'][:,11:]=.01
        torch.testing.assert_close(ref,prepare(net,b)[0]['ref15'])
        with TemporaryDirectory() as d:
            p=Path(d)/'scores.csv'
            score(net,[b],torch.device('cpu'),SimpleNamespace(samples=2),p)
            self.assertIn('task_brier',p.read_text())
if __name__=='__main__':unittest.main()
