import sys,copy
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from assess_physical_subset import development_gate
from assess_neutral_workspaces import designation

class DevelopmentDecision(unittest.TestCase):
    def fixture(self):
        base=dict(summary=dict(accuracy=.8,macro_f1=.38),classes={c:dict(f1=(1 if c=='C' else 0)) for c in 'ABCDE'})
        ref=dict(summary=dict(accuracy=.77,macro_f1=.17))
        row=dict(summary=dict(accuracy=.85,macro_f1=.55),classes=copy.deepcopy(base['classes']),comparison=dict(recovered_classes=['A','B'],recoveries=2,incorrect_corrections=0))
        row['classes']['A']['f1']=.5
        return row,base,ref
    def test_broad_gain_can_pass(self):self.assertTrue(all(development_gate(*self.fixture()).values()))
    def test_C_only_gain_cannot_pass_transfer_gate(self):
        row,b,r=self.fixture();row['comparison']['recovered_classes']=['C'];self.assertFalse(development_gate(row,b,r)['gain_outside_C'])
    def test_macro_gain_does_not_excuse_accuracy_regression(self):
        row,b,r=self.fixture();row['summary']['accuracy']=.79;self.assertFalse(development_gate(row,b,r)['accuracy_over_existing'])
    def test_other_failure_class_cannot_be_sacrificed(self):
        row,b,r=self.fixture();row['classes']['C']['f1']=.8;self.assertFalse(development_gate(row,b,r)['no_failure_class_f1_regression'])
    def test_wrong_class_corrections_count_against_precision(self):
        row,b,r=self.fixture();row['comparison']['incorrect_corrections']=3;self.assertFalse(development_gate(row,b,r)['precision_guard'])

class NeutralRoleInterpretation(unittest.TestCase):
    def test_blue_cloth_is_insufficient(self):
        o=dict(label='instrument work surface',visible_instruments='U',horizontal_surface='T',cloth_cover='T',visible_patient_site='F');self.assertEqual(designation(o),'U')
        o['visible_instruments']='T';self.assertEqual(designation(o),'T')
