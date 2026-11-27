import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import multiclass_rules as R

class MulticlassRules(unittest.TestCase):
    def fact(self,**kw):
        return dict(dict(sterile='T',near='T',back='F',outside='T',contact='F',handling='F',object_belongs='U',clothing='covering_gown'),**kw)
    def test_A_no_clothing_filter(self):
        self.assertIn('A',R.zone_classes(self.fact(back='T',outside='F')))
    def test_unknown_not_noncontact(self):
        self.assertNotIn('B',R.zone_classes(self.fact(contact='U')))
    def test_proxy_uncertainty(self):
        self.assertEqual(R.near(.1,'F'),'U')
        self.assertEqual(R.near(.2,'U'),'U')
        self.assertEqual(R.near(.1,'U',policy='corroborated'),'U')
        self.assertEqual(R.near(.1,'U'),'T')
    def test_joint_conflict_and_no_unknown_demotion(self):
        m=dict(ids=['P','Q','R'],W=3)
        b={p:dict(**{'class':c},start_s=None,end_s=None) for p,c in zip(m['ids'],'EAE')}
        event=lambda c:dict(person='P',target='x',**{'class':c},start_s=0,end_s=1,support=['x'])
        pred,_=R.resolve(m,[event('A'),event('B')],b)
        self.assertEqual(pred,b)
    def test_temporal_support_does_not_mix_people(self):
        m=dict(ids=['P','Q'],W=3,frames=[dict(n=n,t=n/5) for n in [0,4]])
        edges=[dict(self.fact(back='T',outside='F'),person=p,target='z',n=n,t=n/5,id=p) for p,n in [('P',0),('Q',4)]]
        g=dict(zone_edges=edges,pair_edges=[],workspace_sterility={'z':'T'})
        self.assertEqual(len(R.candidates(m,g,'graph')),0)
        self.assertEqual(len(R.candidates(m,g,'flat')),2)
        g['zone_edges'][1]['person']='P'
        self.assertEqual(len(R.candidates(m,g,'graph')),1)
        g['workspace_sterility']['z']='U'
        self.assertEqual(len(R.candidates(m,g,'graph')),0)
    def test_D_motion_corroboration(self):
        f=dict(person='P',target='Q',n=0,t=0,near='T',front='T',passing='T',motion=.01,citations=[0,2],cited=True,id='p')
        g=dict(zone_edges=[],pair_edges=[f],workspace_sterility={});m=dict(W=3,frames=[])
        self.assertEqual(len(R.candidates(m,g,'flat')),1)
        self.assertEqual(len(R.candidates(m,g,'graph')),0)
        f['motion']=.2
        self.assertEqual(len(R.candidates(m,g,'graph')),1)
        f['passing']='U'
        self.assertEqual(len(R.candidates(m,g,'flat')),0)

class SharedExtraction(unittest.TestCase):
    def test_prompts_do_not_consume_gold_or_eligibility(self):
        import multiclass_probe as P
        job=dict(task='zone',person='P1',t=0,views={k:dict(box=[1,2,3,4]) for k in ['context','torso']})
        before=P.request_spec(job)
        job.update(gold='D',context='unsterile',eligible=False)
        self.assertEqual(before,P.request_spec(job))
    def test_unknown_actor_cannot_assert_targets(self):
        import multiclass_probe as P
        o=dict(actor_visible='U',clothing='unclear',targets=[],note='Hidden')
        P.validate(o,dict(task='zone'))
        target=dict(kind='back_table',box=[0,0,100,100],**{k:'U' for k in ['sterile','visual_close','back_faces','contact','instrument_handling','object_belongs']})
        o['targets']=[target]
        with self.assertRaises(ValueError):P.validate(o,dict(task='zone'))

class DuplicateRelations(unittest.TestCase):
    def test_conflicting_same_frame_is_order_independent(self):
        base=dict(sterile='T',near='T',outside='F',contact='F',handling='F',object_belongs='U',clothing='covering_gown',person='P',target='z')
        edges=[dict(base,n=n,t=n/5,id=f'{n}-{back}',back=back) for n in [0,4] for back in ['T','F']]
        m=dict(ids=['P'],W=3,frames=[dict(n=n,t=n/5) for n in [0,4]])
        def run(es):return R.candidates(m,dict(zone_edges=es,pair_edges=[],workspace_sterility={'z':'T'}),'graph')
        self.assertEqual(run(edges),[])
        self.assertEqual(run(list(reversed(edges))),[])

class UnlocalizedUnknown(unittest.TestCase):
    def test_degenerate_box_requires_all_relations_unknown(self):
        import multiclass_probe as P
        t=dict(kind='mayo_stand',box=[532,200,532,798],sterile='T',**{k:'U' for k in ['visual_close','back_faces','contact','instrument_handling','object_belongs']})
        o=dict(actor_visible='T',clothing='unclear',targets=[t],note='Cannot localize')
        P.validate(o,dict(task='zone'))
        t['visual_close']='T'
        with self.assertRaises(ValueError):P.validate(o,dict(task='zone'))

class NormalizationAudit(unittest.TestCase):
    def test_recovery_preserves_raw_and_known_facts(self):
        import tempfile,json,contextlib,io
        import recover_multiclass_unknown as N
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);(r/'results').mkdir()
            job=dict(id='q|zone|P|0',qid='q',n=0,task='zone',person='P',t=0,views={k:dict(box=[0,0,100,100]) for k in ['context','torso']})
            (r/'multiclass_inputs.json').write_text(json.dumps(dict(jobs=[job])))
            (r/'config.json').write_text(json.dumps(dict(model='test',server_settings={})))
            (r/'worker.py').write_text('# original request generator')
            (r/'results/status.json').write_text(json.dumps(dict(stage='needs_review')))
            (r/'results/multiclass_evidence.jsonl').write_text('')
            known=dict(kind='back_table',box=[10,20,40,80],sterile='T',visual_close='T',back_faces='T',contact='F',instrument_handling='F',object_belongs='U')
            unknown=dict(known,box=[50,20,50,80],**{k:'U' for k in ['visual_close','back_faces','contact','instrument_handling','object_belongs']})
            raw=dict(actor_visible='T',clothing='covering_gown',targets=[known,unknown],note='Unlocalized secondary target')
            line=json.dumps(dict(id=job['id'],finish='stop',attempt=2,raw=json.dumps(raw)))+'\n'
            (r/'results/multiclass_attempts.jsonl').write_text(line)
            with contextlib.redirect_stdout(io.StringIO()):N.recover(r)
            recovered=json.loads((r/'results/multiclass_evidence.jsonl').read_text())
            self.assertEqual(recovered['observation']['targets'],[known])
            self.assertEqual((r/'results/multiclass_attempts.jsonl').read_text(),line)
            self.assertEqual((r/'raw_results_before_normalization/multiclass_evidence.jsonl').read_text(),'')
            self.assertEqual(recovered['normalization']['removed_unlocalized_unknown_targets'],[unknown])

class SharedWorkspaceKnowledge(unittest.TestCase):
    def test_known_designation_fills_local_occlusion_without_erasing_conflict(self):
        m=dict(ids=['P'],W=3,frames=[dict(n=n,t=n/5) for n in [0,4]])
        f=dict(person='P',target='W0',sterile='U',near='T',back='T',outside='F',contact='U',handling='U',object_belongs='U',clothing='unclear')
        g=dict(zone_edges=[dict(f,n=n,t=n/5,id=str(n)) for n in [0,4]],pair_edges=[],workspace_sterility={'W0':'T'})
        self.assertEqual(len(R.candidates(m,g,'flat')),0)
        self.assertEqual(len(R.candidates(m,g,'graph')),1)
        g['workspace_sterility']['W0']='U'
        self.assertEqual(R.candidates(m,g,'graph'),[])

class TargetBindingQuality(unittest.TestCase):
    def test_shared_designation_cannot_replace_unknown_target_binding(self):
        f=dict(sterile='T',near='T',back='T',outside='F',contact='F',handling='F',object_belongs='U',clothing='unclear',target_supported='U')
        self.assertEqual(R.zone_classes(f),[])
        f['target_supported']='T';self.assertEqual(R.zone_classes(f),['A'])
