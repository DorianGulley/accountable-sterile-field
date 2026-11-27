import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import actor_contact_probe as P

class ContactRuleTests(unittest.TestCase):
    def manifest(self):return dict(ids=['P1','P2'],W=3,context={'P1':'P1: in the outside zone [unsterile]','P2':'P2: in the scrub zone [sterile]'},frames=[dict(n=i,t=i*.2) for i in range(3)])
    def row(self,n,person='P1',field='back_table',handling='T',surface='U'):
        return dict(id=f'{person}-{n}',n=n,t=n*.2,person=person,observation=dict(field=field,handling=handling,surface_touch=surface,note=''))
    def test_repeated_object_handling_outside_zone_supports_c_without_table_touch(self):
        out=P.contact_spans([self.row(0),self.row(1)],self.manifest());self.assertEqual(out['P1']['class'],'C');self.assertAlmostEqual(out['P1']['end_s'],.4)
    def test_sterile_staff_and_anesthesia_workspace_do_not_trigger_c(self):
        self.assertEqual(P.contact_spans([self.row(0,'P2'),self.row(1,'P2')],self.manifest()),{})
        self.assertEqual(P.contact_spans([self.row(0,field='anesthesia_or_other_equipment'),self.row(1,field='anesthesia_or_other_equipment')],self.manifest()),{})
    def test_hovering_unknowns_single_frame_and_gaps_never_become_contact(self):
        self.assertEqual(P.contact_spans([self.row(0,handling='U'),self.row(1,handling='U')],self.manifest()),{})
        self.assertEqual(P.contact_spans([self.row(0)],self.manifest()),{})
        self.assertEqual(P.contact_spans([self.row(0),self.row(2)],self.manifest()),{})
    def test_unknown_target_must_preserve_uncertainty(self):
        with self.assertRaisesRegex(ValueError,'Unclear'):P.validate(dict(field='unclear',handling='T',surface_touch='U',note=''))

    def test_verification_requires_scrub_attire_and_field_owned_object(self):
        rows=[self.row(0),self.row(1)]
        for r in rows:r['observation'].update(target_clothing='long_sleeved_gown',object_type='field_instrument')
        self.assertEqual(P.contact_spans(rows,self.manifest(),verification=True),{})
        for r in rows:r['observation'].update(target_clothing='scrub_uniform',object_type='personal_device')
        self.assertEqual(P.contact_spans(rows,self.manifest(),verification=True),{})
        for r in rows:r['observation']['object_type']='unclear'
        self.assertEqual(P.contact_spans(rows,self.manifest(),verification=True),{})
        for r in rows:r['observation']['object_type']='field_instrument'
        self.assertIn('P1',P.contact_spans(rows,self.manifest(),verification=True))

    def test_field_subtype_union_preserves_unknown_and_nonfield_breaks(self):
        rows=[self.row(0,field='mayo_stand'),self.row(1,field='back_table')]
        self.assertEqual(P.contact_spans(rows,self.manifest()),{})
        self.assertIn('P1',P.contact_spans(rows,self.manifest(),merge_fields=True))
        rows=[self.row(0),self.row(1,field='anesthesia_or_other_equipment'),self.row(2)]
        self.assertEqual(P.contact_spans(rows,self.manifest(),merge_fields=True),{})

if __name__=='__main__':unittest.main()
