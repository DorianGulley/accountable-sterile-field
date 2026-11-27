import copy
import jsonschema
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import field_intrusion_probe as P

class FieldStateTests(unittest.TestCase):
    def data(self):
        m=dict(frames=[dict(crops={'P1':dict(box_present=True)}) for _ in range(6)])
        o=dict(field='instrument_table',sterile='T',intrusion=['T']*6,touch=['U']*6,note='Hand over workspace; touch unknown.')
        return m,o

    def test_static_intrusion_does_not_require_touch_or_a_transition(self):
        m,o=self.data();P.validate_observation(o,m,'P1')
        with self.assertRaises(jsonschema.ValidationError):P.validate_observation(dict(o,intrusion='TUFTUU'),m,'P1')
        with self.assertRaises(jsonschema.ValidationError):P.validate_observation(dict(o,intrusion=['T']*5),m,'P1')

    def test_unknown_target_and_unboxed_subject_preserve_uncertainty(self):
        m,o=self.data()
        with self.assertRaisesRegex(ValueError,'Unknown target'):P.validate_observation(dict(o,field='unknown'),m,'P1')
        m['frames'][0]['crops']['P1']['box_present']=False
        with self.assertRaisesRegex(ValueError,'unboxed'):P.validate_observation(o,m,'P1')
        o['intrusion'][0]='U';P.validate_observation(o,m,'P1')

    def test_touch_cannot_coexist_with_explicit_no_intrusion(self):
        m,o=self.data();o['intrusion'][0]='F';o['touch'][0]='T'
        with self.assertRaisesRegex(ValueError,'contradicts'):P.validate_observation(o,m,'P1')

if __name__=='__main__':unittest.main()
