import argparse,json,os,struct,tempfile,unittest
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from scripts.probe_graph import main
from scripts.score_graph import keyed
from scripts.graph_report import compare

class GraphCLI(unittest.TestCase):
    def test_tfrecord(self):
        try:
            from waymo_open_dataset.protos import scenario_pb2
            import google_crc32c
        except ImportError:self.skipTest('No optional proto or CRC')
        s=scenario_pb2.Scenario(scenario_id='mock',current_time_index=10,sdc_track_index=0)
        s.timestamps_seconds.extend(np.arange(91)*.1)
        for j,x,y,h in [(3,0,-30,np.pi/2),(7,-25,0,0)]:
            t=s.tracks.add(id=j,object_type=1)
            for i in range(91):t.states.add(center_x=x,center_y=y,heading=h,velocity_x=5,length=4,width=2,valid=True)
        for i,points,links in [(9,[(-50,0),(-10,0)],[10]),(10,[(-10,0),(30,0)],[]),(20,[(0,-50),(0,30)],[])]:
            lane=s.map_features.add(id=i).lane;lane.exit_lanes.extend(links)
            for x,y in points:lane.polyline.add(x=x,y=y,z=0)
        def crc(b):
            z=google_crc32c.value(b);return struct.pack('<I',(((z>>15)|(z<<17))+0xa282ead8)&0xffffffff)
        with tempfile.TemporaryDirectory() as root:
            data=s.SerializeToString();h=struct.pack('<Q',len(data))
            (Path(root)/'training.tfrecord').write_bytes(h+crc(h)+data+crc(data))
            out=Path(root)/'probe'
            with patch.object(sys,'argv',['probe_graph.py','--root',root,'--out',str(out),'--export']):main()
            annotations=keyed(out/'blind.ndjson')
            self.assertEqual(list(annotations),[('mock',7)])
            self.assertIsNone(annotations['mock',7]['acceptable'])
            self.assertNotIn('ranked',annotations['mock',7])
            annotations['mock',7]['acceptable']=[[10,20,0]]
            d=compare(keyed(out/'local_candidates.ndjson'),annotations)
            self.assertEqual(d['variants']['successor']['groups']['all']['pair_recall_at_k'],1.)
            self.assertEqual(d['variants']['current']['groups']['all']['pair_recall_at_k'],0.)
            self.assertEqual(d['variants']['distance']['groups']['all']['pair_recall_at_k'],1.)
