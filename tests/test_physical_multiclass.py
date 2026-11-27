import sys,copy
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physical_multiclass_probe as P
import physical_multiclass_rules as R

class PhysicalSensor(unittest.TestCase):
    def test_region_is_atomic_and_designation_not_prompted(self):
        j=dict(task='zone',person='P',t=0,workspaces=[dict(id='W0',kind='instrument work surface',normalized_box=[0,0,10,10],sterile='T')],views={k:dict(box=[0,0,20,20]) for k in ['context','torso']})
        a=P.request_spec(j);j['workspaces'][0]['sterile']='U'
        self.assertEqual(a,P.request_spec(j))
        self.assertNotIn('sterile',a['schema']['properties']['targets']['items']['properties'])
        j['workspaces'].append(dict(j['workspaces'][0],id='W1'))
        with self.assertRaises(AssertionError):P.request_spec(j)

class RelativePassing(unittest.TestCase):
    def graph(self,parallel=False,passing=True):
        frames=[]
        for i,n in enumerate([0,7,14]):
            ax=i*100 if parallel else 0;bx=i*100+45
            frames.append(dict(n=n,t=n/5,a_box=[ax,0,ax+50,100],b_box=[bx,0,bx+50,100]))
        j=dict(id='pair',task='pair',a='P',b='Q',frames=frames)
        o=dict(a_passes_b='T' if parallel else 'F',b_passes_a='T' if passing else 'F',support_frame_indices=[0,2],frames=[dict(frame_index=i,a_front_b_back='T',b_front_a_back='F',visual_close='T') for i in range(3)])
        m=dict(ids=['P','Q'],W=3,frames=[dict(n=n,t=n/5) for n in [0,7,14]],workspace_nodes=[])
        return m,R.build_graph(m,[j],[dict(id='pair',task='pair',n=-1,observation=o)])
    def test_stationary_front_actor_can_participate_in_relative_pass(self):
        m,g=self.graph();events=R.candidates(m,g,'graph')
        self.assertTrue(any(e['person']=='P' and e['class']=='D' for e in events))
    def test_parallel_translation_is_not_motion_corroboration(self):
        m,g=self.graph(parallel=True)
        self.assertEqual(R.candidates(m,g,'graph'),[])
    def test_standing_front_to_back_alone_is_not_D(self):
        m,g=self.graph(passing=False)
        self.assertEqual(R.candidates(m,g,'flat'),[])
