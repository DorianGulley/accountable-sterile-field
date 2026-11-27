import sys,json
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import neutral_workspace_probe as P

class NeutralGrounding(unittest.TestCase):
    def test_control_expectation_never_enters_prompt(self):
        j=dict(control=True,gold='C',expected='table')
        spec=P.request_spec(j)
        self.assertEqual(spec,P.request_spec({}))
        self.assertIsNone(spec['system'])
        self.assertFalse(spec['guided'])
    def test_fenced_json_preserves_unknown(self):
        o=dict(objects=[dict(bbox_2d=[0,0,0,0],label='unclear',**{k:'U' for k in P.ATTRS})])
        parsed=P.parse_raw('```json\n'+json.dumps(o)+'\n```',{})
        self.assertEqual(parsed,o);P.validate(parsed,{})
    def test_empty_detection_not_a_known_negative_class(self):
        P.validate(dict(objects=[]),{})
        self.assertNotIn('class',P.SCHEMA['properties'])
    def test_known_surface_requires_localized_box(self):
        o=dict(objects=[dict(bbox_2d=[10,20,10,80],label='instrument work surface',**{k:'T' for k in P.ATTRS})])
        with self.assertRaises(ValueError):P.validate(o,{})
