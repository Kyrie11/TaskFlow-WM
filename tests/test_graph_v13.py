import unittest
from types import SimpleNamespace as NS
from collections import Counter
from io import StringIO
import json,numpy as np
from taskflow.prepare import convert
from scripts.probe_graph import examine
from scripts.score_graph import score

class Graph(unittest.TestCase):
    def test_end_to_end(self):
        class Lane:
            def __init__(self,i,points,links=()):
                self.id=i
                self.lane=NS(polyline=[NS(x=x,y=y,z=0) for x,y in points],exit_lanes=links)
            def HasField(self,k):return k=='lane'
        lanes=[Lane(10,[(-40,0),(-10,0)],[11]),Lane(11,[(-10,0),(30,0)]),Lane(20,[(0,-40),(0,40)])]
        cars=[NS(object_type=1,id=j,states=[NS(length=4,width=2,valid=True,heading=yaw,velocity_x=0,velocity_y=5,center_x=x,center_y=y)]*91) for j,x,y,yaw in [(7,0,-20,np.pi/2),(9,-20,0,0)]]
        s=NS(scenario_id='mock',sdc_track_index=0,tracks=cars,current_time_index=10,timestamps_seconds=np.arange(91)*.1,map_features=lanes)
        item,err=convert(s,32,512,64,'agent');self.assertIsNone(err)
        c=Counter();buf=StringIO();examine(s,item,c,buf)
        self.assertEqual(c['current_agents'],0);self.assertEqual(c['successor_agents'],1)
        self.assertEqual(c['reference_retained'],1)
        line=json.loads(buf.getvalue());self.assertEqual(line['ranked'][0]['id'],[11,20,0])
        labels={('mock',9):dict(acceptable=[[11,20,0]]),('missing',3):dict(acceptable=[[1,2,0]]),
                ('unknown',5):dict(acceptable=None),('empty',1):dict(acceptable=[])}
        res=score({('mock',9):line},labels)
        self.assertEqual(res['unknown'],1);self.assertEqual(res['groups']['all']['scene_recall_at_k'],.5)
