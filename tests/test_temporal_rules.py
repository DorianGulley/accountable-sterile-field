"""Offline behavioral tests for extraction-only and local idea-5 inference."""
import ast
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'tests')]
import evidence_c4 as E
import temporal_rules as T
from test_evidence_c4 import manifest, good_evidence, FakeServer, A, reply


def record(m, facts):
    parts = [dict(part_id=p['part_id'], a=p['a'], b=p['b'], coverage=good_evidence(m, p)['coverage'],
                  facts=[dict(f) for f in facts]) for p in m['parts']]
    return dict(qid=m['qid'], input_sha256=m['input_sha256'], parts=parts,
                extraction_provenance={'test': True}, evidence_sha256=E.sha(parts))


def fact(pred, value='T', target='sterile field', start=0, end=2, kind='zone', person='P1', fid=None):
    return dict(fact_id=fid or pred, person=person, target_type=kind, target=target, predicate=pred,
                value=value, start_s=start, end_s=end, source='mixed',
                frame_ids=[f'part1_f{int(start*5):03d}', f'part1_f{max(int(start*5), int(end*5)-1):03d}'],
                context_ids=['zone_P1'], note='')


def a_facts():
    return [fact(p) for p in ['target_zone_is_sterile', 'within_one_foot', 'back_faces_zone']]


class RuleTests(unittest.TestCase):
    def decide(self, facts):
        m = manifest()
        return T.decide(m, record(m, facts))['decisions']['P1']

    def test_a_same_target_and_positive_overlap_required(self):
        self.assertEqual(self.decide(a_facts())['prediction']['class'], 'A')
        fs = a_facts(); fs[-1]['target'] = 'unrelated field'
        self.assertEqual(self.decide(fs)['status'], 'abstain')
        fs = a_facts(); fs[-1].update(start_s=2, end_s=3)
        self.assertEqual(self.decide(fs)['status'], 'abstain')

    def test_unknown_contradiction_and_single_frame_do_not_support(self):
        fs = a_facts(); fs[-1]['value'] = 'U'
        self.assertEqual(self.decide(fs)['status'], 'abstain')
        fs = a_facts() + [fact('back_faces_zone', 'F', fid='conflict')]
        self.assertEqual(self.decide(fs)['status'], 'abstain')
        self.assertEqual(self.decide([dict(f, end_s=0) for f in a_facts()])['status'], 'abstain')

    def test_single_cited_frame_cannot_establish_event_duration(self):
        fs = [dict(f, frame_ids=['part1_f000']) for f in a_facts()]
        self.assertEqual(self.decide(fs)['reason'], 'insufficient_temporal_evidence')

    def test_b_requires_no_contact_and_separate_origin(self):
        fs = [fact('target_zone_is_sterile'), fact('within_one_foot'), fact('contact', 'F'),
              fact('person_in_unsterile_zone', target='outside')]
        self.assertEqual(self.decide(fs)['prediction']['class'], 'B')
        fs[2]['value'] = 'U'
        self.assertEqual(self.decide(fs)['status'], 'abstain')
        fs[2]['value'] = 'F'; fs[3]['target'] = 'sterile field'
        self.assertEqual(self.decide(fs)['status'], 'abstain')

    def test_c_contact_or_entry(self):
        for pred in ['contact', 'enters_zone']:
            fs = [fact('target_zone_is_sterile'), fact(pred), fact('person_in_unsterile_zone', target='outside')]
            self.assertEqual(self.decide(fs)['prediction']['class'], 'C')

    def test_crossing_uses_immediately_preceding_origin_only_for_visual_entry(self):
        fs = [fact('target_zone_is_sterile'), fact('enters_zone', start=1, end=2),
              fact('person_in_unsterile_zone', target='outside', end=0.8)]
        self.assertEqual(self.decide(fs)['prediction']['class'], 'C')
        fs[1]['predicate'] = 'contact'
        self.assertEqual(self.decide(fs)['status'], 'abstain')
        fs[1]['predicate'] = 'enters_zone'; fs[2]['end_s'] = 0.4
        self.assertEqual(self.decide(fs)['status'], 'abstain')
        fs[2]['end_s'] = 0.8; fs[1]['value'] = 'U'
        self.assertEqual(self.decide(fs)['status'], 'abstain')

    def test_same_class_overlapping_targets_resolve_without_merging_disjoint_behavior(self):
        fs = a_facts() + [dict(f, target='second sterile field', fact_id=f['fact_id']+'2') for f in a_facts()]
        d = self.decide(fs)
        self.assertEqual(d['prediction']['class'], 'A')
        self.assertEqual(len(d['candidates']), 2)
        fs[-1]['value'] = 'U'
        self.assertEqual(self.decide(fs)['prediction']['class'], 'A')

    def test_d_is_directional_and_requires_motion(self):
        m = manifest()
        fs = [fact(p, target='P2', kind='person') for p in ['within_one_foot', 'passing', 'front_faces_other_back']]
        ds = T.decide(m, record(m, fs))['decisions']
        self.assertEqual(ds['P1']['prediction']['class'], 'D')
        self.assertEqual(ds['P2']['status'], 'abstain')
        fs[1]['value'] = 'U'
        self.assertEqual(self.decide(fs)['status'], 'abstain')

    def test_conflicts_and_disjoint_events_abstain(self):
        fs = a_facts() + [fact('contact'), fact('person_in_unsterile_zone', target='outside')]
        self.assertEqual(self.decide(fs)['reason'], 'multiple_supported_events')
        fs = a_facts() + [dict(f, fact_id=f['fact_id']+'2', start_s=2.5, end_s=3) for f in a_facts()]
        self.assertEqual(self.decide(fs)['reason'], 'multiple_supported_events')

    def test_missing_and_no_positive_evidence_never_become_e(self):
        self.assertEqual(self.decide([])['status'], 'abstain')
        m = manifest()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); manifests = root/'manifests.jsonl'
            manifests.write_text(json.dumps(m)+'\n')
            report = T.run(manifests, root/'absent.jsonl', root/'out')
            self.assertEqual(report['expected_people'], len(m['ids']))
            self.assertEqual(report['coverage'], 0)
            row = E.read_jsonl(root/'out/out_arm-temporal-rules-c4.jsonl')[0]
            self.assertGreater(row['abstained_people'], 0)
            self.assertEqual(json.loads(row['text']), {})

    def test_cache_tampering_and_duplicate_or_unknown_windows_rejected(self):
        m = manifest(); p = m['parts'][0]
        r = record(m, good_evidence(m, p)['facts'])
        T.validate_record(m, r)
        bad = copy.deepcopy(r); bad['parts'][0]['facts'][0]['value'] = 'T'
        with self.assertRaisesRegex(ValueError, 'checksum'): T.validate_record(m, bad)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mp=root/'m'; ep=root/'e'
            mp.write_text(json.dumps(m)+'\n'); ep.write_text((json.dumps(r)+'\n')*2)
            with self.assertRaisesRegex(ValueError, 'duplicate'): T.run(mp, ep, root/'out')
            ep.write_text(json.dumps(dict(r, qid='unknown'))+'\n')
            with self.assertRaisesRegex(ValueError, 'unknown'): T.run(mp, ep, root/'out')

    def test_saved_graph_preserves_provenance_and_partial_predictions(self):
        m = manifest(); r=record(m, a_facts())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mp=root/'m'; ep=root/'e'
            mp.write_text(json.dumps(m)+'\n'); ep.write_text(json.dumps(r)+'\n')
            report=T.run(mp, ep, root/'out')
            self.assertEqual(report['supported_people'], 1)
            self.assertEqual(report['abstained_people'], 1)
            graph=E.read_jsonl(root/'out/temporal_graphs.jsonl')[0]
            self.assertEqual(graph['context'], m['context'])
            self.assertEqual(graph['edges'][0]['source'], 'mixed')
            row=E.read_jsonl(root/'out/out_arm-temporal-rules-c4.jsonl')[0]
            self.assertEqual(json.loads(row['text'])['P1']['class'], 'A')
            self.assertGreater(row['abstained_people'], 0)
            people, units, _=A.evaluate([row], {m['qid']:dict(ids=m['ids'],W=m['W'],gold={'P1':'A','P2':'E'})},
                                       {m['qid']:{'P1':[(0,2)],'P2':[]}}, ['C4'])
            self.assertEqual([r['prediction'] for r in people], ['A','INVALID'])
            self.assertTrue(units[0]['invalid'])

    def test_parts_are_not_merged(self):
        m = manifest(W=32); r = record(m, [])
        for i,p in enumerate(r['parts']):
            p['facts'] = [dict(f, start_s=i*8, end_s=(i+1)*8) for f in a_facts()]
        self.assertEqual(T.decide(m,r)['decisions']['P1']['reason'], 'multiple_supported_events')


class CompactContractTests(unittest.TestCase):
    def raw(self):
        return {'facts':[dict(person='P2',target='scrub zone',predicate=pred,value='T',
                              start_s=0,end_s=1.4,frame_ids=['part1_f000','part1_f007'],context_ids=[])
                         for pred in ('within_one_foot','back_faces_zone')]}

    def test_metadata_is_derived_without_changing_observations_or_filling_unknowns(self):
        import graph_evidence_contract as G
        m=manifest();part=m['parts'][0];raw=self.raw();before=copy.deepcopy(raw)
        obj,audit=G.normalize(raw,m,part)
        self.assertEqual(raw,before)
        for original,derived in zip(raw['facts'],obj['facts']):
            for key,value in original.items():self.assertEqual(derived[key],value)
        self.assertEqual(obj['coverage']['P1']['unresolved'],list(E.DOMAINS))
        self.assertIn('contact',obj['coverage']['P2']['unresolved'])
        self.assertNotIn('proximity',obj['coverage']['P2']['unresolved'])
        self.assertEqual(audit['contract'],G.VERSION)
        self.assertEqual(E.schema_errors(obj,E.evidence_schema(m,part,quality=3)),[])
        self.assertEqual(E.evidence_invariants(m,part,quality=3)(obj),[])

    def test_generation_schema_bounds_records_and_rejects_wrong_target_predicate_pairs(self):
        import graph_evidence_contract as G
        m=manifest();schema=G.generation_schema(m,m['parts'][0]);raw=self.raw()
        self.assertEqual(E.schema_errors(raw,schema),[])
        wrong=copy.deepcopy(raw);wrong['facts'][0].update(target='P1',predicate='contact')
        self.assertTrue(E.schema_errors(wrong,schema))
        self.assertTrue(E.schema_errors({'facts':raw['facts']*11},schema))
        self.assertNotIn('coverage',schema['properties'])

    def test_literal_context_is_audited_and_cannot_invent_crossing_or_passing(self):
        import graph_evidence_contract as G
        m=manifest();part=m['parts'][0];obj,_=G.normalize(self.raw(),m,part)
        ctx=G.context_facts(m,part,obj['facts'])
        self.assertEqual({f['predicate'] for f in ctx},{'person_in_unsterile_zone','target_zone_is_sterile'})
        self.assertTrue(all(f['source']=='context' and not f['frame_ids'] for f in ctx))
        r=record(m,obj['facts']);r['parts'][0]['coverage']=obj['coverage'];r['extraction_provenance']={'evidence_quality_contract':3};r['evidence_sha256']=E.sha(r['parts'])
        T.validate_record(m,r)
        graph=T.decide(m,r)
        self.assertEqual(graph['decisions']['P2']['prediction']['class'],'A')
        self.assertEqual(graph['decisions']['P1']['status'],'abstain')
        self.assertTrue(any(f['source']=='context' for f in graph['edges']))

    def test_runner_adapts_raw_fact_payload_and_preserves_raw_attempt(self):
        import graph_evidence_contract as G
        m=manifest();calls=[]
        def call(messages,cap,schema):
            calls.append(schema)
            self.assertEqual(schema['required'],['facts'])
            return reply(self.raw())
        with tempfile.TemporaryDirectory() as d,patch.object(E,'QUALITY_CONTRACT',3),patch.object(E,'FACT_QUALITY',True),patch.object(E,'CALL',call):
            runner=E.Runner(Path(d),extract_only=True,cache_parts=True)
            runner.process(m)
            self.assertEqual(len(calls),1)
            saved=runner.evidence[m['qid']]
            T.validate_record(m,saved)
            self.assertEqual(saved['extraction_provenance']['evidence_quality_contract'],3)
            self.assertEqual(json.loads(E.read_jsonl(runner.paths['attempts'])[0]['text']),self.raw())
            self.assertIn('normalization_audit',saved['parts'][0])


class QualityContractTests(unittest.TestCase):
    def test_empty_resolved_checklist_rejected_but_explicit_unknowns_allowed(self):
        m=manifest(); part=m['parts'][0]; obj=good_evidence(m,part);obj['facts']=[]
        self.assertTrue(E.evidence_invariants(m,part,quality=2)(obj))
        for person in m['ids']:obj['coverage'][person]['unresolved']=list(E.DOMAINS)
        self.assertTrue(E.evidence_invariants(m,part,quality=2)(obj))  # supplied context must be grounded
        no_context=dict(m,context={})
        self.assertEqual(E.evidence_invariants(no_context,part,quality=2)(obj),[])
        schema=E.evidence_schema(m,part,quality=2)
        self.assertEqual(schema['$defs']['coverage_entry']['properties']['frame_ids']['maxItems'],2)


class ExtractionOnlyTests(unittest.TestCase):
    def test_no_classifier_call_and_resume_uses_cache(self):
        m=manifest(); fake=FakeServer([m])
        with tempfile.TemporaryDirectory() as d, patch.object(E, 'CALL', fake):
            runner=E.Runner(Path(d), extract_only=True)
            runner.process(m)
            self.assertEqual(len(fake.calls), 1)
            self.assertEqual(fake.calls[0]['messages'][0]['content'], E.EXTRACT_SYSTEM)
            runner=E.Runner(Path(d), extract_only=True)
            runner.process(m)
            self.assertEqual(len(fake.calls), 1)
            self.assertFalse(runner.paths['out'].exists())
            T.validate_record(m, runner.evidence[m['qid']])

    def test_extraction_command_reports_missing_windows_without_classifying(self):
        from argparse import Namespace
        m = manifest(); fake = FakeServer([m], extract=lambda *a: {'error': 'failure', 'detail': 'test'})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root/'evidence_c4_manifests.jsonl').write_text(json.dumps(m)+'\n')
            args = Namespace(arms_dir=root, out_dir=root, workers=1, limit=None, extract_max_tokens=4096,
                             classify_max_tokens=2048, retry_failed=True, reclassify=False, extract_only=True)
            with patch.object(E, 'CALL', fake), patch.object(E, 'server_version', return_value='test'):
                with contextlib.redirect_stdout(io.StringIO()): E.cmd_run(args)
            report=json.loads((root/'evidence_c4_extraction_status.json').read_text())
            self.assertFalse(report['complete'])
            self.assertEqual(report['missing_or_failed_qids'], [m['qid']])
            self.assertTrue(all(c['messages'][0]['content'] == E.EXTRACT_SYSTEM for c in fake.calls))

    def test_long_windows_serialize_while_short_windows_share_workers(self):
        from argparse import Namespace
        import threading
        ms=[manifest('qa',3),manifest('qb',3),manifest('qc',8),manifest('qd',32)]
        server=FakeServer(ms);barrier=threading.Barrier(2);lock=threading.Lock()
        active={'short':0,'long':0};maximum=dict(active)
        def call(messages,cap,schema):
            kind='short' if any(('Clip: '+q+';') in json.dumps(messages) for q in ('qa','qb')) else 'long'
            with lock:
                active[kind]+=1;maximum[kind]=max(maximum[kind],active[kind])
                if kind=='long':self.assertEqual(active['short'],0)
            try:
                if kind=='short':barrier.wait(timeout=2)
                else:threading.Event().wait(0.01)
                return server(messages,cap,schema)
            finally:
                with lock:active[kind]-=1
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'evidence_c4_manifests.jsonl').write_text(''.join(json.dumps(m)+'\n' for m in ms))
            args=Namespace(arms_dir=root,out_dir=root,workers=2,limit=None,extract_max_tokens=4096,
                           classify_max_tokens=2048,retry_failed=True,reclassify=False,extract_only=True,
                           cache_parts=True,serial_long=True)
            with patch.object(E,'CALL',call),patch.object(E,'server_version',return_value='test'):
                with contextlib.redirect_stdout(io.StringIO()):E.cmd_run(args)
            self.assertEqual(maximum,{'short':2,'long':1})
            self.assertTrue(json.loads((root/'evidence_c4_extraction_status.json').read_text())['complete'])

    def test_completed_parts_survive_failure_and_resume_with_provenance_checks(self):
        m=manifest(W=32)
        def broken(m,p,messages):
            return dict(error='failure',detail='test interruption') if p['part_id']=='part3' else reply(good_evidence(m,p))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); fake=FakeServer([m],extract=broken)
            with patch.object(E,'CALL',fake):
                runner=E.Runner(root,extract_only=True,cache_parts=True)
                runner.process(m)
            self.assertEqual(len(E.read_jsonl(root/'evidence_c4_parts.jsonl')),2)
            self.assertFalse(runner.evidence)
            fixed=FakeServer([m])
            with patch.object(E,'CALL',fixed):
                runner=E.Runner(root,extract_only=True,cache_parts=True)
                runner.process(m)
            self.assertEqual(len(fixed.calls),2)  # only parts 3 and 4
            self.assertIn(m['qid'],runner.evidence)
            rows=E.read_jsonl(root/'evidence_c4_parts.jsonl'); rows[0]['part']['facts'][0]['value']='T'
            (root/'evidence_c4_parts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            runner=E.Runner(root,extract_only=True,cache_parts=True)
            with self.assertRaisesRegex(ValueError,'checksum'):runner.should_process(m)

    def test_failed_extraction_has_no_scoring_answer(self):
        m=manifest(); fake=FakeServer([m], extract=lambda *a: {'error':'failure', 'detail':'synthetic failure'})
        with tempfile.TemporaryDirectory() as d, patch.object(E, 'CALL', fake):
            runner=E.Runner(Path(d), extract_only=True)
            runner.process(m)
            self.assertFalse(runner.paths['out'].exists())
            self.assertFalse(runner.evidence)
            self.assertTrue(runner.should_process(m))


class CloudWorkerTests(unittest.TestCase):
    def test_cloud_launcher_starts_without_paid_one_minute_delay_and_compiles_remote_setup(self):
        import temporal_cloud_control as C
        import qwen_full_supervisor as S
        calls=[]
        def command(args,**kwargs):
            calls.append(args)
            return 'TERMINATED\n' if 'describe' in args else ''
        def remote(config,source): compile(source,'<remote-setup>','exec')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'config.json').write_text(json.dumps(dict(vm='vm',project='p',zone='z',remote_dir='/data/test')))
            with patch.object(S,'command',command),patch.object(S,'remote_python',remote), \
                 patch.object(C.subprocess,'Popen',return_value=type('Process',(),{'pid':123})()), \
                 patch.object(C.time,'sleep',side_effect=AssertionError('unnecessary delay')):
                with contextlib.redirect_stdout(io.StringIO()): C.launch(root,wait_for_capacity=True)
            self.assertTrue(any('start' in args for args in calls))


    def test_token_count_handles_mapping_and_list_tokenizer_results(self):
        from temporal_cloud_worker import count_prompt_tokens
        class Tokenizer:
            def __init__(self, result): self.result=result
            def apply_chat_template(self,*a,**kw): return self.result
            def convert_tokens_to_ids(self,*a): return 99
        for encoded in [[1,99,2], {'input_ids':[1,99,2],'attention_mask':[1,1,1]}, {'input_ids':[[1,99,2]]}]:
            self.assertEqual(count_prompt_tokens(Tokenizer(encoded),[],1),146)
        with self.assertRaises(ValueError): count_prompt_tokens(Tokenizer([1,2,3]),[],1)

    def test_full_selection_and_alternating_subset(self):
        from temporal_cloud_worker import select_windows
        windows={f'q{w}-{n}':dict(W=w,gold={'P1':'A' if n%2 else 'E'})
                 for w in (3,8,32) for n in range(4)}
        qs=select_windows(windows,{'3':2,'8':2,'32':0},2026)
        self.assertEqual(len(qs),4)
        self.assertEqual([windows[q]['gold']['P1'] for q in qs],['A','E','A','E'])
        self.assertEqual(set(select_windows(windows,{'3':None,'8':None,'32':None},2026)),set(windows))

    def test_snapshot_restores_nested_manifests_and_refuses_paths_outside_allowlist(self):
        import tarfile
        import qwen_full_supervisor as S
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); archive=root/'snapshot.tgz'
            with tarfile.open(archive,'w:gz') as t:
                info=tarfile.TarInfo('arms/evidence_c4_manifests.jsonl'); data=b'{}\n';info.size=len(data)
                t.addfile(info,io.BytesIO(data))
            S.extract_snapshot(archive,root/'out')
            self.assertEqual((root/'out/arms/evidence_c4_manifests.jsonl').read_bytes(),data)
            with tarfile.open(archive,'w:gz') as t:
                info=tarfile.TarInfo('../outside');info.size=1;t.addfile(info,io.BytesIO(b'x'))
            with self.assertRaises(ValueError):S.extract_snapshot(archive,root/'out')


if __name__ == '__main__': unittest.main()
