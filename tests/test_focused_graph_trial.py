"""Safety of paired diagnostic inputs and evidence timing, independent of a GPU."""
import json
import pickle
import hashlib
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import jsonschema
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import focused_graph_trial as F

class FocusedTests(unittest.TestCase):
    def manifest(self):
        return dict(ids=['P1','P2'],visible_ids=['P1','P2'],W=3,context={'P1':'P1: in the scrub zone [sterile]'},pairs={'P1':['P2']},frames=[dict(t=i/5,overview=f'o{i}.jpg',crops={'P1':dict(file=f'c{i}.jpg',box_present=True)}) for i in range(6)])

    def test_equal_image_budget_and_timestamps_with_only_crop_content_changed(self):
        m=self.manifest();root=Path('/tmp/focused-input')
        a=F.messages(root,m,'P1','zone','overview');b=F.messages(root,m,'P1','zone','focused')
        self.assertEqual(a[0],b[0])
        self.assertEqual([r for r in a[1]['content'] if r['type']=='text'],[r for r in b[1]['content'] if r['type']=='text'])
        ai=[r for r in a[1]['content'] if r['type']=='image_url'];bi=[r for r in b[1]['content'] if r['type']=='image_url']
        self.assertEqual(len(ai),7);self.assertEqual(len(ai),len(bi));self.assertEqual(ai[0],bi[0]);self.assertNotEqual(ai[1],bi[1])
        self.assertNotIn('gold',json.dumps(a))

    def test_unknown_pair_cannot_claim_motion_and_citations_must_fit(self):
        m=self.manifest();sch=F.schema(m,'P1','pair');obj=dict(target='unknown',within_one_foot='U',passing='U',front_faces_other_back='U',start_s=0,end_s=1,frame_indices=[0,5],note='Not observable')
        F.validate(obj,m,'pair',sch)
        with self.assertRaisesRegex(ValueError,'Unknown pair'):F.validate(dict(obj,passing='T'),m,'pair',sch)
        with self.assertRaisesRegex(ValueError,'Cited frame'):F.validate(dict(obj,end_s=.4),m,'pair',sch)

    def test_decoding_adapter_drops_only_backend_uniqueness_not_validation(self):
        m=self.manifest();sch=F.schema(m,'P1','pair');decoded=F.decoding_schema(sch)
        self.assertNotIn('uniqueItems',decoded['properties']['frame_indices'])
        self.assertTrue(sch['properties']['frame_indices']['uniqueItems'])
        obs=dict(target='unknown',within_one_foot='U',passing='U',front_faces_other_back='U',start_s=0,end_s=1,frame_indices=[0,0],note='Unknown')
        with self.assertRaises(jsonschema.ValidationError):F.validate(obs,m,'pair',sch)

    def test_http_400_body_retained_and_fanout_stops_at_first_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'assets').mkdir();m=self.manifest();m.update(qid='q1',session='dev',split='diagnostic')
            (root/'focused_manifest.json').write_text(json.dumps([m]));(root/'config.json').write_text(json.dumps(dict(model='test',server_settings={})))
            calls=[]
            def server(req,timeout):
                if isinstance(req,str):return io.BytesIO(b'{"data":[{"id":"test"}]}')
                calls.append(req)
                raise urllib.error.HTTPError(req.full_url,400,'Bad schema',{},io.BytesIO(b'Unsupported schema keyword'))
            with patch.object(F.urllib.request,'urlopen',server),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'Backend rejected'):F.run(root)
            self.assertEqual(len(calls),1)
            logged=F.rows(root/'focused_attempts.jsonl')
            self.assertEqual(logged[0]['http_status'],400)
            self.assertIn('Unsupported schema keyword',logged[0]['error'])

    def test_scoring_preserves_abstention_and_labels_baseline_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d);root=parent/'trial';(root/'kit/data').mkdir(parents=True);(root/'assets').mkdir()
            m=self.manifest();m.update(qid='q1',session='dev',split='diagnostic')
            (root/'focused_manifest.json').write_text(json.dumps([m]));config=dict(model='test',server_settings={})
            (root/'config.json').write_text(json.dumps(config));(root/'worker.py').write_text('frozen test worker')
            sig=F.sha(dict(manifest=[m],assets={},source=hashlib.sha256((root/'worker.py').read_bytes()).hexdigest(),model='test',server={}))
            windows={'q1':dict(W=3,ids=['P1','P2'],gold={'P1':'C','P2':'E'})}
            with (root/'kit/data/inputs_full_min0.4.pkl').open('wb') as f:pickle.dump(windows,f)
            (root/'kit/data/gold_intervals_full.json').write_text(json.dumps({'q1':{'P1':[[0,1]]}}))
            m['context']['P1']='P1: in the outside zone [unsterile]'
            (root/'focused_manifest.json').write_text(json.dumps([m]));sig=F.sha(dict(manifest=[m],assets={},source=hashlib.sha256((root/'worker.py').read_bytes()).hexdigest(),model='test',server={}))
            obs=dict(target='unmapped sterile surface',sterile='T',within_one_foot='T',back_faces_zone='F',contact='T',enters_zone='F',start_s=0,end_s=1,frame_indices=[0,5],note='Visible contact')
            F.append(root/'focused_evidence.jsonl',dict(id='q1|P1|zone|focused',qid='q1',person='P1',task='zone',arm='focused',signature=sig,observation=obs,observation_sha256=F.sha(obs)))
            bp=parent/'full-v2-001/results';bp.mkdir(parents=True)
            F.append(bp/'out_qwen_bf16.jsonl',dict(qid='q1',cond='C4',text=json.dumps({p:dict(**{'class':'E'},start_s=None,end_s=None) for p in ['P1','P2']})))
            with contextlib.redirect_stdout(io.StringIO()):F.analyze(root)
            report=json.loads((root/'analysis/paired_report.json').read_text())
            self.assertEqual(report['focused']['supported'],1)
            self.assertEqual(report['focused']['metrics']['invalid_class_rate'],.5)
            self.assertEqual(report['overview']['supported'],0)
            self.assertEqual(report['focused']['baseline_fallback_metrics']['accuracy'],1)
            self.assertEqual(report['baseline']['metrics']['accuracy'],.5)
            # A crop around an absent ID must not turn another person's contact
            # into a confident graph correction, even with valid JSON/citations.
            m['frames'][0]['crops']['P1']['box_present']=False
            (root/'focused_manifest.json').write_text(json.dumps([m]))
            saved=F.rows(root/'focused_evidence.jsonl')[0]
            saved['signature']=F.sha(dict(manifest=[m],assets={},source=hashlib.sha256((root/'worker.py').read_bytes()).hexdigest(),model='test',server={}))
            (root/'focused_evidence.jsonl').write_text(json.dumps(saved)+'\n')
            with contextlib.redirect_stdout(io.StringIO()):F.analyze(root)
            report=json.loads((root/'analysis/paired_report.json').read_text())
            self.assertEqual(report['focused']['supported'],0)
            self.assertEqual(len(report['focused']['grounding_rejections']),1)
            self.assertEqual(F.rows(root/'focused_evidence.jsonl')[0]['observation']['contact'],'T')

    def test_interrupted_cache_tail_removed_before_append(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cache';p.write_bytes(b'{"id":1}\n{"id":')
            self.assertEqual(F.rows(p,repair=True),[{'id':1}]);F.append(p,{'id':2})
            self.assertEqual(F.rows(p),[{'id':1},{'id':2}])
            p.write_bytes(b'{"id":3}')
            self.assertEqual(F.rows(p,repair=True),[{'id':3}]);F.append(p,{'id':4})
            self.assertEqual(F.rows(p),[{'id':3},{'id':4}])

if __name__=='__main__':unittest.main()
