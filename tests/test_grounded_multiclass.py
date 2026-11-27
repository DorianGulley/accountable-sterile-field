import sys,json
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import grounded_multiclass_probe as P
import prepare_grounded_subset as PREP
import grounded_multiclass_rules as R

class GroundedSensors(unittest.TestCase):
    def test_localizer_has_no_actor_or_label_inputs(self):
        j=dict(task='workspace');spec=P.request_spec(j)
        j.update(person='P7',gold='D',context='unsterile')
        self.assertEqual(spec,P.request_spec(j))
        P.validate(dict(targets=[],note='No visible surface'),j)
    def test_zero_width_surface_not_grounding(self):
        with self.assertRaises(ValueError):P.validate(dict(targets=[dict(kind='back_table',box=[100,0,100,200],sterile='T')],note=''),dict(task='workspace'))
    def test_typed_workspace_association(self):
        j=dict(id='q|workspace|0',qid='q',task='workspace',rect=[0,0,2048,1152])
        row=dict(id=j['id'],task='workspace',observation=dict(targets=[dict(kind=k,box=[100,200,600,700],sterile='T') for k in ['back_table','mayo_stand']]))
        nodes=PREP.merged_nodes([j],[row])['q']
        self.assertEqual(len(nodes),2)
        self.assertNotEqual(nodes[0]['id'],nodes[1]['id'])
    def test_sterility_conflict_preserved(self):
        self.assertEqual(R.consensus(['T','U']),'T')
        self.assertEqual(R.consensus(['T','F']),'U')
    def test_zone_requires_exact_workspace_binding(self):
        j=dict(task='zone',workspaces=[dict(id='W0'),dict(id='W1')])
        rel=lambda wid:dict(workspace_id=wid,**{k:'U' for k in P.RELATIONS})
        o=dict(actor_visible='T',clothing='unclear',targets=[rel('W0'),rel('W1')],note='')
        P.validate(o,j)
        o['targets'][1]['workspace_id']='W0'
        with self.assertRaises(ValueError):P.validate(o,j)
    def test_details_not_motion_frames(self):
        j=dict(task='pair')
        frame=lambda n:dict(frame_index=n,a_front_b_back='U',b_front_a_back='U',visual_close='U')
        o=dict(a_passes_b='U',b_passes_a='U',support_frame_indices=[0,2],frames=[frame(n) for n in range(3)],note='')
        P.validate(o,j)
        o['support_frame_indices']=[0,4]
        with self.assertRaises(Exception):P.validate(o,j)

class WorkspaceVerification(unittest.TestCase):
    def test_nonworkspace_cannot_be_sterile_surface(self):
        import workspace_verifier as V
        j=dict(candidates=[dict(id='C0')]);t=dict(id='C0',field='non_workspace',matches_proposal='T',sterile='T',box=[0,0,0,0],note='Floor')
        with self.assertRaises(ValueError):V.validate(dict(targets=[t]),j)
        t['sterile']='F';V.validate(dict(targets=[t]),j)
    def test_uncertain_proposal_is_not_known_surface(self):
        import workspace_verifier as V
        j=dict(candidates=[dict(id='C0')]);t=dict(id='C0',field='unclear',matches_proposal='U',sterile='U',box=[0,0,0,0],note='Occluded')
        V.validate(dict(targets=[t]),j)
        t.update(field='back_table',matches_proposal='T',sterile='T')
        with self.assertRaises(ValueError):V.validate(dict(targets=[t]),j)

class UncertainNodeGeometry(unittest.TestCase):
    def fixture(self,sterility):
        node=dict(id='W0',kind='back_table',box=[0,500,500,600],sterile='U',bounds_quality='proposal_roi',detections=[dict(sterile=v) for v in sterility])
        m=dict(ids=['P'],W=3,context={'P':'P: in the outside zone [unsterile]'},frames=[dict(n=0,t=0)],workspace_nodes=[node])
        j=dict(id='q|zone|P|0',task='zone',person='P',n=0,t=0,person_box=[400,0,500,700],workspaces=[dict(id='W0',box=node['box'])])
        target=dict(workspace_id='W0',sterile='T',visual_close='U',back_faces='T',contact='F',instrument_handling='F',object_belongs='U')
        row=dict(id=j['id'],task='zone',observation=dict(actor_visible='T',clothing='scrub_uniform',targets=[target]))
        return m,j,row
    def test_coarse_overlap_not_positive_proximity(self):
        m,j,row=self.fixture(['U']);g=R.build_graph(m,[j],[row],policy='relaxed')
        self.assertEqual(g['zone_edges'][0]['near'],'U')
        self.assertEqual(g['zone_edges'][0]['sterile'],'T')
    def test_node_conflict_not_erased_by_actor_view(self):
        m,j,row=self.fixture(['T','F']);g=R.build_graph(m,[j],[row])
        self.assertEqual(g['zone_edges'][0]['sterile'],'U')
        self.assertEqual(g['workspace_sterility']['W0'],'U')

class PairSampling(unittest.TestCase):
    def test_context_endpoints_and_closest_interior(self):
        frames=[dict(a_box=[0,0,10,100],b_box=[gap+10,0,gap+20,100]) for gap in [20,15,10,0,30]]
        self.assertEqual(PREP.motion_frame_indices(frames),[0,3,4])

class AtomicObjectBinding(unittest.TestCase):
    def test_only_the_selected_crop_enters_request(self):
        import workspace_atomic_verifier as V
        j=dict(candidates=[dict(id='C2',image=dict(file='floor_crop.jpg',sha256='abc'))],context=dict(file='other_tables.jpg',sha256='def'))
        self.assertEqual(V.images(j),[j['candidates'][0]['image']])
        self.assertEqual(len(V.request_spec(j)['text']),1)
