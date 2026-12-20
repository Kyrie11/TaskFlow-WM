import unittest,tempfile,struct
import numpy as np
import torch
from taskflow.physics import step,decode,project,bounds,inverse_target
from taskflow.features import features,resource,MODES
from taskflow.synthetic import item,paired
from taskflow.model import WorldModel,rollout,train_loss
from taskflow.data import split_for,Writer,Scenes
from taskflow.prepare import records,intersections,convert

def batch():
    d=item(4);return {k:torch.from_numpy(v)[None] if isinstance(v,np.ndarray) and v.dtype.kind not in 'US' else [str(v)] for k,v in d.items()}

class TestPilot(unittest.TestCase):
    def setUp(self):torch.manual_seed(17);torch.set_num_threads(2)
    def test_kinematics(self):
        x=torch.tensor([[0.,0.,0.,.01,-6.,0.],[0.,0.,0.,10.,0.,0.]])
        u=torch.tensor([[-100.,2.],[100.,2.]])
        q=project(x,u);lo,hi=bounds(x)
        self.assertTrue(((q>=lo)&(q<=hi)).all())
        y=step(x,u);self.assertTrue((y[:,3]>=0).all());self.assertTrue(torch.isfinite(y).all())
        self.assertAlmostEqual(float(y[0,3]),0.)
    def test_no_future_or_early_action(self):
        b=batch();model=WorldModel('hybrid',32).eval();h=5
        e=torch.zeros(1,h,2);f=e.clone();f[:,:,0]=-2
        N=rollout(model,b,10,h,ego_actions=e);F=rollout(model,b,10,h,ego_actions=f)
        torch.testing.assert_close(N['x'][:,0,1:],F['x'][:,0,1:])
        Z=rollout(model,b,10,h,ego_actions=f,freeze=N['u'])
        torch.testing.assert_close(N['x'][:,:,1:],Z['x'][:,:,1:])
        c={k:v.clone() if torch.is_tensor(v) else v for k,v in b.items()}
        c['x'][:,11:,1:]=999;c['valid'][:,11:,1:]=False
        A=rollout(model,c,10,h,ego_actions=e)
        torch.testing.assert_close(N['x'],A['x'])
    def test_null_and_modes(self):
        b=batch();b['lane_mask'].zero_();b['conflict_mask'].zero_()
        x=b['x'][:,10];v=b['valid'][:,10]
        for mode in MODES:
            f=features(x,v,b,mode);self.assertEqual(f.shape[-1],48)
            self.assertTrue(torch.isfinite(f).all());self.assertTrue((f[~v]==0).all())
        _,m=resource(x,v,b);self.assertTrue((m['lane_id']==-1).all())
    def test_rigid_resource(self):
        b=batch();x=b['x'][:,10].clone();v=b['valid'][:,10];r,_=resource(x,v,b)
        a=.8;R=torch.tensor([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]],dtype=x.dtype)
        t=torch.tensor([8.,-4.]);xx=x.clone();xx[...,:2]=x[...,:2]@R+t;xx[...,2]+=a
        bb=dict(b);bb['lanes']=(b['lanes'].reshape(1,-1,2,2)@R+t).reshape_as(b['lanes']);bb['conflicts']=b['conflicts']@R+t
        rr,_=resource(xx,v,bb);torch.testing.assert_close(r,rr,atol=1e-4,rtol=1e-4)
    def test_permutation_resource(self):
        b=batch();x=b['x'][:,10];v=b['valid'][:,10];r,m=resource(x,v,b)
        p=torch.tensor([0,3,2,1,4,7,6,5]);bb=dict(b);bb['size']=b['size'][:,p];bb['ids']=b['ids'][:,p]
        rr,mm=resource(x[:,p],v[:,p],bb);torch.testing.assert_close(r[:,p],rr)
        torch.testing.assert_close(m['front_id'][:,p],mm['front_id'])
    def test_gradient(self):
        b=batch()
        for mode in MODES:
            m=WorldModel(mode,32);loss,_=train_loss(m,b,10,3);loss.backward()
            self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
    def test_split_and_shards(self):
        self.assertIsNone(split_for('x','training','junction','junction'))
        self.assertEqual(split_for('x','validation','junction','junction'),'test_ood')
        self.assertEqual(split_for('x','validation','corridor','junction'),'test_id')
        with tempfile.TemporaryDirectory() as d:
            w=Writer(d,1);w.add('train',item(1));w.close({'dataset':'test'})
            self.assertEqual(Scenes(d,'train')[0]['sid'],'toy-1')
    def test_intersection(self):
        a=np.array([[-2,0,2,0],[0,-2,0,2]],float)
        np.testing.assert_allclose(intersections(a,np.array([1,2]),np.zeros(2)),[[0,0]])
        self.assertEqual(len(intersections(a,np.array([1,2]),np.array([0,8]))),0)
    def test_toy_paired(self):
        d=item(3);y,u=paired(d,20,6,-2.)
        np.testing.assert_allclose(y[0,:,1:],y[2,:,1:]);np.testing.assert_allclose(y[0,0,1:],y[1,0,1:])
        self.assertGreater(np.max(abs(y[1,:,1:,3]-y[2,:,1:,3])),.01)
    def test_proto_reader(self):
        try:from waymo_open_dataset.protos import scenario_pb2
        except ImportError:self.skipTest('Optional WOMD proto unavailable')
        s=scenario_pb2.Scenario(scenario_id='mock',current_time_index=10,sdc_track_index=0)
        s.timestamps_seconds.extend(np.arange(91)*.1)
        for j in range(2):
            t=s.tracks.add(id=j+1,object_type=1)
            for i in range(91):t.states.add(center_x=i+j*10,center_y=0,heading=0,velocity_x=10,length=4,width=2,valid=True)
        mf=s.map_features.add(id=3)
        for x in range(-20,60,5):mf.lane.polyline.add(x=x,y=0,z=0)
        d,err=convert(s,n=4,m=32,k=4);self.assertIsNone(err);self.assertEqual(d['x'].shape,(91,4,6))
        try:import google_crc32c
        except ImportError:self.skipTest('Optional CRC package unavailable')
        def crc(b):
            x=google_crc32c.value(b);return struct.pack('<I',(((x>>15)|(x<<17))+0xa282ead8)&0xffffffff)
        data=s.SerializeToString();h=struct.pack('<Q',len(data))
        with tempfile.TemporaryDirectory() as p:
            path=p+'/test.tfrecord'
            with open(path,'wb') as f:f.write(h+crc(h)+data+crc(data))
            self.assertEqual(list(records(path)),[data])
if __name__=='__main__':unittest.main()
