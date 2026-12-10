"""Offline tests for the C4 evidence-first arm: no network, GPU or course data. Needs jsonschema."""
import copy
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import evidence_c4 as E

SYSTEM = ('You are an expert observer of sterile technique in an orthopedic operating room.\n'
          'You will see {N} frames from a {W}-second clip recorded by a fixed wall camera,\n'
          'sampled at 5 frames per second. Each frame is preceded by its timestamp.\n')
QUESTION = 'For EACH labeled person, choose exactly ONE option ... Labeled persons in this clip: {ids} ... between 0 and {W}'
C3 = {'P1': 'P1: in the scrub zone [sterile]',
      'P2': 'P2: in the outside zone [unsterile] (0.0–2.0 s), then in the scrub zone [sterile] (2.0–3.0 s)'}
C2 = {'P1': 'P1: in a sterile zone', 'P2': 'P2: in an unsterile zone (0.0–2.0 s), then in a sterile zone (2.0–3.0 s)'}


def frames(qid, n):
    out = []
    for k in range(n):
        out += [{'type': 'text', 'text': f'<t={k / 5:.1f} s>'},
                {'type': 'image_url', 'image_url': {'url': f'file:///data/pkg/frames/{qid}/f{k:03d}.jpg'}}]
    return out


def context(cond):
    lines = [] if cond == 'C0' else ['Surgical phase: surgery']
    if cond == 'C2': lines += list(C2.values())
    if cond in ('C3', 'C4', 'C4g'): lines += list(C3.values())
    return lines


def base_unit(qid, cond, W, ids=('P1', 'P2')):
    """Same structure as the kit builder's output (single for 3/8 s, chunked for 32 s)."""
    ids = list(ids); n = W * 5
    system = SYSTEM.format(N=n, W=W) + {'C4': '\nCOMMENTARY', 'C4g': '\nGUIDELINES'}.get(cond, '')
    ctx = [{'type': 'text', 'text': '\n'.join(context(cond))}] if context(cond) else []
    question = {'type': 'text', 'text': QUESTION.format(ids=', '.join(ids), W=W)}
    base = dict(custom_id=f'{qid}|{cond}', qid=qid, cond=cond, W=W, ids=ids)
    if W != 32:
        return dict(base, kind='single', messages=[{'role': 'system', 'content': system},
                                                   {'role': 'user', 'content': frames(qid, n) + ctx + [question]}])
    pairs = frames(qid, n)
    chunks = [dict(system=system.replace('frames', f'part {j + 1} frames'), frames=pairs[j * 80:(j + 1) * 80],
                   a=j * 8.0, b=(j + 1) * 8.0) for j in range(4)]
    return dict(base, kind='chunked', chunks=chunks, ctx=ctx, question=question['text'])

spec = importlib.util.spec_from_file_location('analysis', ROOT / 'scripts/analyze_baseline.py')
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)


def window(qid, W):
    return base_unit(qid, 'C4', W), base_unit(qid, 'C0', W)


def manifest(qid='q1', W=3):
    return E.build_manifest(*window(qid, W))


def good_evidence(m, part):
    first = part['frames'][0]
    return {
        'coverage': {p: {'checked': list(E.DOMAINS), 'unresolved': ['contact'], 'frame_ids': [first['frame_id']]}
                     for p in m['ids']},
        'facts': [
            dict(fact_id='e01', person='P2', target_type='zone', target='field near patient', predicate='contact',
                 value='U', start_s=first['t'], end_s=first['t'] + 0.4, source='visual', frame_ids=[first['frame_id']],
                 context_ids=[], note='Hand is occluded near boundary.'),
            dict(fact_id='e02', person='P2', target_type='zone', target='outside zone', predicate='person_in_unsterile_zone',
                 value='T', start_s=part['a'], end_s=part['b'], source='context', frame_ids=[], context_ids=['zone_P2'],
                 note=''),
            dict(fact_id='e03', person='P1', target_type='person', target='P2', predicate='front_faces_other_back',
                 value='F', start_s=first['t'], end_s=first['t'], source='visual', frame_ids=[first['frame_id']],
                 context_ids=[], note='')]}


def good_classification(m, fact_ids):
    return {'predictions': {'P1': {'class': 'E', 'start_s': None, 'end_s': None},
                            'P2': {'class': 'C', 'start_s': 1.0, 'end_s': 2.0}},
            'audit': {'P1': {'fact_ids': fact_ids[-1:], 'context_ids': [], 'uncertain': False, 'note': 'Negative pass.'},
                      'P2': {'fact_ids': fact_ids[:1], 'context_ids': ['zone_P2'], 'uncertain': True, 'note': 'U contact.'}}}


def reply(obj_or_text, finish='stop'):
    text = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text)
    return dict(text=text, finish=finish, usage=dict(prompt_tokens=100, completion_tokens=50), latency=0.1)


class FakeServer:
    """Answers extraction and classification calls from the request itself; can be told to fail."""
    def __init__(self, manifests, extract=None, classify=None):
        self.by = {m['qid']: m for m in manifests}; self.calls = []
        self.extract, self.classify = extract, classify

    def __call__(self, messages, max_tokens, schema):
        self.calls.append(dict(messages=messages, max_tokens=max_tokens, schema=schema))
        text = json.dumps(messages)
        qid = re.search(r'Clip: (\w+);', text).group(1); m = self.by[qid]
        if messages[0]['content'] == E.EXTRACT_SYSTEM:
            a = float(re.search(r'current part: \[([0-9.]+),', text).group(1))
            part = next(p for p in m['parts'] if p['a'] == a)
            return self.extract(m, part, messages) if self.extract else reply(good_evidence(m, part))
        ids = re.findall(r'fact_id\\*":\\*"(part\d+:e\d+)', text)
        return self.classify(m, ids, messages) if self.classify else reply(good_classification(m, ids))


def run(manifests, fake, out=None, **kw):
    old = E.CALL; E.CALL = fake
    try:
        runner = E.Runner(out, **kw)
        for m in manifests:
            runner.process(m)
    finally:
        E.CALL = old
    return {k: E.read_jsonl(p) for k, p in runner.paths.items()}


class HandoffTextTests(unittest.TestCase):
    def test_prompts_are_verbatim(self):
        doc = (ROOT / 'docs/c4_evidence_first_handoff.md').read_text()
        blocks = re.findall(r'```text\n(.*?)\n```', doc, re.S)
        self.assertEqual(blocks[0], E.EXTRACT_SYSTEM)
        self.assertEqual(blocks[1], E.EXTRACT_USER_HEAD + '\n{original_timestamp_image_pairs_with_frame_ids}\n'
                         + E.EXTRACT_USER_TAIL)
        self.assertEqual(blocks[2], E.CLASSIFY_SYSTEM); self.assertEqual(blocks[3], E.CLASSIFY_USER)
        self.assertIn(E.RETRY, doc)


class ManifestTests(unittest.TestCase):
    def test_frames_parts_and_verbatim_context(self):
        m = manifest('q1', 32)
        self.assertEqual([(p['part_id'], p['a'], p['b']) for p in m['parts']],
                         [('part1', 0, 8), ('part2', 8, 16), ('part3', 16, 24), ('part4', 24, 32)])
        f = m['parts'][1]['frames'][0]
        self.assertEqual((f['frame_id'], f['t'], f['label']), ('part2_f000', 8.0, '<t=8.0 s>'))
        self.assertEqual(m['context']['commentary'], 'COMMENTARY')
        self.assertEqual(m['context']['phase'], 'Surgical phase: surgery')
        self.assertTrue(m['context']['zone_P2'].startswith('P2: in the outside zone [unsterile]'))
        self.assertNotIn('gold', json.dumps(m))

    def test_tampering_is_detected_and_wrong_units_rejected(self):
        m = manifest(); E.check_manifest(m)
        bad = copy.deepcopy(m); bad['context']['phase'] = 'Surgical phase: closing'
        with self.assertRaises(ValueError):
            E.check_manifest(bad)
        c4, c0 = window('q1', 3)
        with self.assertRaises(ValueError):
            E.build_manifest(c0, c4)
        with self.assertRaises(ValueError):
            E.build_manifest(base_unit('q1', 'C4g', 3), c0)

    def test_extraction_request_shape(self):
        m = manifest('q1', 8); part = m['parts'][0]
        msgs = E.extraction_messages(m, part, E.evidence_schema(m, part))
        content = msgs[1]['content']
        self.assertEqual(msgs[0]['content'], E.EXTRACT_SYSTEM)
        self.assertTrue(content[0]['text'].startswith('Clip: q1; duration: 8 seconds; current part: [0, 8].'))
        self.assertEqual(content[1]['text'], 'part1_f000 <t=0.0 s>')
        self.assertEqual(sum(c['type'] == 'image_url' for c in content), 40)
        self.assertEqual(content[-1]['text'], E.EXTRACT_USER_TAIL)
        self.assertIn('"commentary":"COMMENTARY"', content[0]['text'])


class ParsingAndSchemaTests(unittest.TestCase):
    def setUp(self):
        self.m = manifest(); self.part = self.m['parts'][0]
        self.schema = E.evidence_schema(self.m, self.part); self.check = E.evidence_invariants(self.m, self.part)

    def outcome(self, obj, finish='stop'):
        text = obj if isinstance(obj, str) else json.dumps(obj)
        return E.response_check(text, finish, self.schema, self.check)

    def test_good_evidence_passes(self):
        obj, errors = self.outcome(good_evidence(self.m, self.part))
        self.assertEqual(errors, []); self.assertIsNotNone(obj)

    def test_strict_json(self):
        for text in ['{"a": 1, "a": 2}', '{"a": NaN}', '{"a": 1e999}', '{"a": 1} trailing', 'Here: {"a": 1}']:
            with self.assertRaises(ValueError, msg=text):
                E.strict_json(text)
        self.assertEqual(E.strict_json('  {"a": 1.5}\n'), {'a': 1.5})

    def test_truncation_and_schema_violations(self):
        self.assertIn('cut off', self.outcome(good_evidence(self.m, self.part), 'length')[1][0])
        cases = []
        x = good_evidence(self.m, self.part); x['extra'] = 1; cases.append(x)
        x = good_evidence(self.m, self.part); del x['coverage']['P1']; cases.append(x)
        x = good_evidence(self.m, self.part); x['facts'][0]['frame_ids'] = ['part9_f000']; cases.append(x)
        x = good_evidence(self.m, self.part); x['facts'][0]['person'] = 'P9'; cases.append(x)
        x = good_evidence(self.m, self.part); x['facts'][0]['value'] = 'yes'; cases.append(x)
        x = good_evidence(self.m, self.part); x['facts'][1]['context_ids'] = ['zone_P9']; cases.append(x)
        x = good_evidence(self.m, self.part); x['facts'][0]['start_s'] = '1'; cases.append(x)
        for obj in cases:
            parsed, errors = self.outcome(obj)
            self.assertIsNone(parsed); self.assertTrue(errors)

    def test_cross_field_invariants(self):
        def broken(change):
            obj = good_evidence(self.m, self.part); change(obj)
            return self.check(obj)
        f0 = lambda o: o['facts'][0]
        rules = [
            lambda o: o['coverage']['P1'].update(checked=list(E.DOMAINS)[:6]),
            lambda o: o['coverage']['P1'].update(checked=list(E.DOMAINS)[:6] + ['contact']),
            lambda o: o['coverage']['P1'].update(unresolved=['contact', 'contact']),
            lambda o: o['coverage']['P1'].update(frame_ids=[]),
            lambda o: o['facts'][1].update(fact_id='e01'),
            lambda o: f0(o).update(start_s=-1),
            lambda o: f0(o).update(end_s=99),
            lambda o: f0(o).update(start_s=1.0, end_s=0.5),
            lambda o: f0(o).update(predicate='passing'),
            lambda o: o['facts'][2].update(target='P1'),
            lambda o: o['facts'][2].update(target='someone'),
            lambda o: f0(o).update(context_ids=['zone_P1']),
            lambda o: o['facts'][1].update(frame_ids=[self.part['frames'][0]['frame_id']]),
            lambda o: f0(o).update(source='mixed'),
            lambda o: f0(o).update(frame_ids=[self.part['frames'][-1]['frame_id']]),
        ]
        for i, rule in enumerate(rules):
            self.assertTrue(broken(rule), f'rule {i} was not caught')
        ok = good_evidence(self.m, self.part); ok['facts'][0]['target_type'] = 'person'
        ok['facts'][0]['target'] = 'P1'; ok['facts'][0]['predicate'] = 'within_one_foot'
        self.assertEqual(self.check(ok), [])  # within_one_foot accepts a person target

    def test_classification_rules(self):
        ids = ['part1:e01', 'part1:e02']
        schema = E.classification_schema(self.m, ids); check = E.classification_invariants(self.m, ids)
        good = good_classification(self.m, ids)
        self.assertEqual(E.response_check(json.dumps(good), 'stop', schema, check)[1], [])
        changes = [lambda o: o['predictions']['P1'].update(start_s=0.0),
                   lambda o: o['predictions']['P2'].update(start_s=2.0),
                   lambda o: o['predictions']['P2'].update(end_s=9.0),
                   lambda o: o['audit']['P1'].update(fact_ids=[], uncertain=False),
                   lambda o: o['audit']['P1'].update(fact_ids=['part3:e09']),
                   lambda o: o['audit']['P1'].update(note='x' * 161),
                   lambda o: o.update(extra=1),
                   lambda o: o['predictions'].pop('P2')]
        for change in changes:
            obj = copy.deepcopy(good); change(obj)
            self.assertIsNone(E.response_check(json.dumps(obj), 'stop', schema, check)[0])
        empty = E.classification_schema(self.m, [])
        self.assertEqual(empty['$defs']['audit']['properties']['fact_ids']['maxItems'], 0)

    def test_generation_schema_is_inlined(self):
        gen = E.inline(self.schema)
        text = json.dumps(gen)
        self.assertNotIn('$ref', text); self.assertNotIn('$defs', text); self.assertNotIn('uniqueItems', text)
        self.assertEqual(gen['properties']['coverage']['required'], self.m['ids'])


class PipelineTests(unittest.TestCase):
    def test_end_to_end_and_scoring(self):
        ms = [manifest('q1', 3), manifest('q2', 32)]
        fake = FakeServer(ms)
        with tempfile.TemporaryDirectory() as d:
            out = run(ms, fake, Path(d))
            self.assertEqual(len(fake.calls), (1 + 1) + (4 + 1))      # extraction parts + one classification each
            self.assertTrue(all(c['max_tokens'] == 4096 for c in fake.calls if 'coverage' in json.dumps(c['schema'])))
            classify = [c for c in fake.calls if c['messages'][0]['content'] == E.CLASSIFY_SYSTEM]
            self.assertTrue(all(c['max_tokens'] == 2048 for c in classify))
            self.assertNotIn('image_url', json.dumps(classify)); self.assertNotIn('file://', json.dumps(classify))
            self.assertIn('part4:e01', json.dumps(classify[-1]['messages']))  # namespaced fact IDs
            rows = out['out']
            self.assertEqual([r['custom_id'] for r in rows], ['q1|C4', 'q2|C4'])
            self.assertEqual(set(json.loads(rows[0]['text'])), {'P1', 'P2'})   # predictions only
            self.assertEqual(len(out['audit']), 2); self.assertEqual(len(out['evidence']), 2)
            self.assertEqual(len(rows[1]['stages']), 5)
            self.assertTrue(all(r['prompt_sha256'] == E.PROMPT_HASHES and r['input_sha256'] for r in rows))
            windows = {m['qid']: {'W': m['W'], 'ids': m['ids'], 'gold': {'P1': 'E', 'P2': 'C'}} for m in ms}
            people, units, _ = A.evaluate(rows, windows, {q: {'P2': [[1.0, 2.0]]} for q in windows}, ['C4'])
            self.assertEqual(A.summary(people, units)['accuracy'], 1)
            before = len(fake.calls)
            run(ms, fake, Path(d))                                  # resume: nothing is redone
            self.assertEqual(len(fake.calls), before)

    def test_retry_includes_errors_and_both_attempts_are_saved(self):
        ms = [manifest('q1', 3)]; state = {'n': 0}

        def extract(m, part, messages):
            state['n'] += 1
            if state['n'] == 1:
                obj = good_evidence(m, part); obj['facts'][0]['start_s'] = -5
                return reply(obj)
            self.assertIn('Your response failed validation:', messages[-1]['content'])
            self.assertIn('interval must satisfy', messages[-1]['content'])
            return reply(good_evidence(m, part))
        with tempfile.TemporaryDirectory() as d:
            out = run(ms, FakeServer(ms, extract=extract), Path(d))
            self.assertNotIn('error', out['out'][0]); self.assertTrue(out['out'][0]['retried'])
            attempts = [a for a in out['attempts'] if a['stage'] == 'extract']
            self.assertEqual([a['attempt'] for a in attempts], [1, 2]); self.assertTrue(attempts[0]['errors'])

    def test_failed_extraction_is_never_classified_or_scored_as_E(self):
        ms = [manifest('q2', 32)]

        def extract(m, part, messages):
            return reply('{"coverage": {}}') if part['part_id'] == 'part3' else reply(good_evidence(m, part))
        fake = FakeServer(ms, extract=extract)
        with tempfile.TemporaryDirectory() as d:
            out = run(ms, fake, Path(d))
            row = out['out'][0]
            self.assertEqual(row['error'], 'extraction_failed'); self.assertEqual(row['text'], '')
            self.assertFalse(any(c['messages'][0]['content'] == E.CLASSIFY_SYSTEM for c in fake.calls))
            self.assertEqual(len(fake.calls), 2 + 2)                # parts 1-2 once, part 3 twice, part 4 never
            self.assertEqual(out['evidence'], [])
            windows = {'q2': {'W': 32, 'ids': ['P1', 'P2'], 'gold': {'P1': 'E', 'P2': 'E'}}}
            people, _, _ = A.evaluate([row], windows, {}, ['C4'])
            self.assertEqual({p['prediction'] for p in people}, {'INVALID'})

    def test_over_limit_is_not_retried(self):
        ms = [manifest('q1', 8)]
        over = lambda m, part, messages: dict(error='over_limit', detail="maximum context length is 15000", latency=0)
        fake = FakeServer(ms, extract=over)
        with tempfile.TemporaryDirectory() as d:
            out = run(ms, fake, Path(d))
            self.assertEqual(out['out'][0]['error'], 'over_limit'); self.assertEqual(len(fake.calls), 1)

    def test_classification_resumes_from_cached_evidence(self):
        ms = [manifest('q1', 3)]
        broken = FakeServer(ms, classify=lambda m, ids, msgs: dict(error='transport_error', detail='down', latency=0))
        with tempfile.TemporaryDirectory() as d:
            out = run(ms, broken, Path(d))
            self.assertEqual(out['out'][0]['error'], 'classification_failed')
            fixed = FakeServer(ms)
            out = run(ms, fixed, Path(d), retry_failed=True)
            self.assertEqual(len(fixed.calls), 1)                     # classification only
            self.assertNotIn('error', out['out'][0])
            self.assertEqual(len(out['out']), 1)                     # failed scoring row replaced


class RecoveryTests(unittest.TestCase):
    def test_failed_rows_need_explicit_retry_and_successes_are_skipped(self):
        ms = [manifest()]
        broken = FakeServer(ms, classify=lambda *args: dict(error='transport_error', detail='down', latency=0))
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            run(ms, broken, directory)
            fixed = FakeServer(ms)
            out = run(ms, fixed, directory)
            self.assertEqual(fixed.calls, [])
            self.assertEqual(out['out'][0]['error'], 'classification_failed')
            out = run(ms, fixed, directory, retry_failed=True)
            self.assertEqual(len(fixed.calls), 1)
            self.assertEqual(len(out['out']), 1)
            self.assertNotIn('error', out['out'][0])
            self.assertEqual(len(out['attempts']), 3)  # failed attempt remains in history
            again = FakeServer(ms)
            run(ms, again, directory, retry_failed=True)
            self.assertEqual(again.calls, [])

    def test_extraction_failure_retries_extraction_and_keeps_one_scoring_row(self):
        ms = [manifest()]
        broken = FakeServer(ms, extract=lambda *args: reply('{}'))
        with tempfile.TemporaryDirectory() as d:
            out = run(ms, broken, Path(d))
            self.assertEqual(out['out'][0]['error'], 'extraction_failed')
            fixed = FakeServer(ms)
            out = run(ms, fixed, Path(d), retry_failed=True)
            self.assertEqual(len(fixed.calls), 2)
            self.assertEqual(len(out['out']), 1)
            self.assertNotIn('error', out['out'][0])

    def test_changed_inputs_are_rejected_even_for_completed_units(self):
        m = manifest()
        with tempfile.TemporaryDirectory() as d:
            run([m], FakeServer([m]), Path(d))
            changed = copy.deepcopy(m)
            changed['context']['commentary'] = 'Different input'
            changed['input_sha256'] = E.sha({k: v for k, v in changed.items() if k != 'input_sha256'})
            fake = FakeServer([changed])
            with self.assertRaisesRegex(ValueError, 'saved inputs differ'):
                run([changed], fake, Path(d))
            self.assertEqual(fake.calls, [])

    def test_stale_extraction_prompt_schema_model_and_settings_are_rejected(self):
        from unittest.mock import patch
        m = manifest()
        with tempfile.TemporaryDirectory() as d:
            run([m], FakeServer([m]), Path(d))
            hashes = dict(E.PROMPT_HASHES, extract_system='changed')
            cases = [(patch.object(E, 'PROMPT_HASHES', hashes), {}),
                     (patch.dict(E.BASE_SCHEMA, title='changed schema'), {}),
                     (patch.dict(E.os.environ, MODEL_ID='another-model'), {}),
                     (patch.dict(E.os.environ, {}), {'extract_tokens': 2048}),
                     (patch.dict(E.os.environ, {}), {'server_version': 'different'})]
            for change, kwargs in cases:
                with change, self.assertRaisesRegex(ValueError, 'stale extraction provenance'):
                    run([m], FakeServer([m]), Path(d), **kwargs)

    def test_reclassification_reuses_evidence_and_retains_original_extraction_provenance(self):
        from unittest.mock import patch
        m = manifest()
        with tempfile.TemporaryDirectory() as d:
            first = run([m], FakeServer([m]), Path(d))
            hashes = dict(E.PROMPT_HASHES, classify_system='changed')
            with patch.object(E, 'PROMPT_HASHES', hashes):
                fake = FakeServer([m])
                with self.assertRaisesRegex(ValueError, 'classifier changed'):
                    run([m], fake, Path(d))
                self.assertEqual(fake.calls, [])
                out = run([m], fake, Path(d), reclassify=True)
            self.assertEqual(len(fake.calls), 1)
            self.assertEqual(len(out['out']), 1)
            self.assertEqual(out['evidence'], first['evidence'])
            self.assertEqual(out['out'][0]['extraction_provenance'], first['out'][0]['extraction_provenance'])
            self.assertEqual(out['out'][0]['classification_provenance']['prompts']['classify_system'], 'changed')
            self.assertEqual(len(out['audit']), 2)

    def test_cached_evidence_is_checked_for_checksum_and_semantic_validity(self):
        m = manifest()
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            out = run([m], FakeServer([m]), directory)
            path = directory / 'evidence_c4_evidence.jsonl'
            record = out['evidence'][0]
            record['parts'][0]['facts'][0]['start_s'] = -5
            path.write_text(json.dumps(record) + '\n')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                run([m], FakeServer([m]), directory)
            record['evidence_sha256'] = E.sha(record['parts'])
            path.write_text(json.dumps(record) + '\n')
            with self.assertRaisesRegex(ValueError, 'cached evidence failed validation'):
                run([m], FakeServer([m]), directory)

    def test_legacy_cache_without_provenance_is_rejected(self):
        m = manifest()
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            out = run([m], FakeServer([m]), directory)
            record = out['evidence'][0]
            record.pop('extraction_provenance')
            (directory / 'evidence_c4_evidence.jsonl').write_text(json.dumps(record) + '\n')
            with self.assertRaisesRegex(ValueError, 'stale extraction provenance'):
                run([m], FakeServer([m]), directory)

    def test_interrupted_tail_is_quarantined_before_append(self):
        m = manifest()
        for name in ('out_arm-evidence-c4.jsonl', 'evidence_c4_evidence.jsonl',
                     'evidence_c4_audit.jsonl', 'evidence_c4_attempts.jsonl'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                directory = Path(d)
                (directory / name).write_bytes(b'{"qid":"interrupted')
                out = run([m], FakeServer([m]), directory)
                self.assertEqual(len(out['out']), 1)
                self.assertNotIn('error', out['out'][0])
                backup = list((directory / 'recovery').glob('*.original'))
                self.assertEqual(len(backup), 1)
                self.assertEqual(backup[0].read_bytes(), b'{"qid":"interrupted')
                self.assertEqual(len(list((directory / 'recovery').glob('*.quarantined'))), 1)

    def test_missing_newline_preserves_valid_row_and_corruption_stops_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'rows.jsonl'
            p.write_text('{"qid":"q1"}')
            E.recover_jsonl(p)
            self.assertEqual(E.read_jsonl(p), [{'qid': 'q1'}])
            self.assertTrue(p.read_bytes().endswith(b'\n'))
            E.recover_jsonl(p)
            self.assertEqual(len(list((p.parent / 'recovery').glob('*.original'))), 1)
            for raw in (b'{broken}\n{"qid":"q2"}\n', b'{broken}\n', b'{"qid":"q1","qid":"q2"}\n'):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    E.recover_jsonl(p)
                self.assertEqual(p.read_bytes(), raw)
                with self.assertRaises(ValueError):
                    E.read_jsonl(p)

    def test_duplicate_scoring_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, 'out_arm-evidence-c4.jsonl')
            p.write_text('{"qid":"q1"}\n{"qid":"q1"}\n')
            with self.assertRaisesRegex(ValueError, 'duplicate saved qid'):
                E.Runner(Path(d))

    def test_evidence_string_limits_match_original_contract(self):
        m = manifest(); part = m['parts'][0]
        for field, length in (('note', 161), ('target', 101)):
            obj = good_evidence(m, part)
            obj['facts'][0][field] = 'x' * length
            self.assertTrue(E.schema_errors(obj, E.evidence_schema(m, part)))


class MakeTests(unittest.TestCase):
    def test_make_writes_manifests_and_size_report(self):
        units = [base_unit(q, c, W) for q, W in [('q1', 3), ('q2', 32)] for c in ('C0', 'C1', 'C2', 'C3', 'C4', 'C4g')]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'r.jsonl').write_text(''.join(json.dumps(u) + '\n' for u in units))
            args = type('A', (), dict(requests=d / 'r.jsonl', out=d / 'arms', qids_file=None, extract_max_tokens=4096))
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                E.cmd_make(args)
            report = json.loads((d / 'arms/evidence_c4_make.json').read_text())
            self.assertEqual(report['windows'], 2)
            self.assertEqual(report['extraction_estimate']['32s']['parts'], 4)
            self.assertEqual(len(E.read_jsonl(d / 'arms/evidence_c4_manifests.jsonl')), 2)


class FirstPilotRegressionTests(unittest.TestCase):
    """pilot-evidence-c4-004: pretty-printed JSON, every frame listed in coverage, then empty facts on retry."""
    def setUp(self):
        self.m = manifest('q1', 3); self.part = self.m['parts'][0]
        self.schema = E.evidence_schema(self.m, self.part); self.check = E.evidence_invariants(self.m, self.part)

    def outcome(self, obj):
        return E.response_check(json.dumps(obj, indent=2), 'stop', self.schema, self.check)

    def test_the_pilots_empty_answer_is_rejected(self):
        frames = [f['frame_id'] for f in self.part['frames']]
        pilot = {'coverage': {p: {'checked': list(E.DOMAINS), 'unresolved': [], 'frame_ids': frames}
                              for p in self.m['ids']}, 'facts': []}
        parsed, errors = self.outcome(pilot)
        self.assertIsNone(parsed)
        self.assertTrue(any('maxItems' in e or 'is too long' in e or 'at most 3' in e for e in errors), errors)
        pilot['coverage'] = {p: dict(c, frame_ids=frames[:2]) for p, c in pilot['coverage'].items()}
        parsed, errors = self.outcome(pilot)
        self.assertIsNone(parsed)
        self.assertTrue(all('no facts and no unresolved domains' in e for e in errors), errors)
        self.assertEqual(len(errors), len(self.m['ids']))

    def test_no_facts_is_allowed_only_with_unresolved_domains(self):
        obj = good_evidence(self.m, self.part)
        obj['facts'] = []; obj['coverage']['P1']['unresolved'] = ['orientation']
        self.assertEqual(self.check(obj), [])
        obj['coverage']['P1']['unresolved'] = []
        self.assertTrue(self.check(obj))
        obj = good_evidence(self.m, self.part)
        for c in obj['coverage'].values():
            c['unresolved'] = []
        self.assertEqual(self.check(obj), [])  # every person has at least one fact

    def test_frame_citation_caps(self):
        frames = [f['frame_id'] for f in self.part['frames']]
        obj = good_evidence(self.m, self.part); obj['coverage']['P1']['frame_ids'] = frames[:4]
        self.assertIsNone(self.outcome(obj)[0])
        obj = good_evidence(self.m, self.part)
        obj['facts'][0].update(start_s=self.part['a'], end_s=self.part['b'], frame_ids=frames[:5])
        self.assertIsNone(self.outcome(obj)[0])
        obj['facts'][0]['frame_ids'] = frames[:4]
        self.assertIsNotNone(self.outcome(obj)[0])
        gen = json.dumps(E.inline(self.schema))
        self.assertIn('"maxItems": 3', gen); self.assertIn('"maxItems": 4', gen)

    def test_cut_off_retry_message_asks_for_shorter_not_emptier(self):
        errors = E.response_check('{"coverage": {', 'length', self.schema, self.check)[1]
        self.assertIn('not by leaving out facts', errors[0])

    def test_frame_catalog_is_compact_and_complete(self):
        m = manifest('q2', 32)
        msgs = E.classification_messages(m, [], E.classification_schema(m, []))
        text = msgs[1]['content'][0]['text']
        line = next(l for l in text.splitlines() if l.startswith('Frame catalog without image URLs: '))
        catalog = json.loads(line.split(': ', 1)[1])
        self.assertEqual(len(catalog), 160); self.assertEqual(catalog['part4_f039'], 31.8)
        self.assertNotIn('part_id', line)

    def test_classifier_view_is_lossless(self):
        record = [dict(part_id='part1', a=0.0, b=3.0, **good_evidence(self.m, self.part))]
        evidence = E.namespaced_evidence(record)
        view = E.classifier_view(evidence)
        self.assertNotIn('checked', json.dumps(view))
        self.assertEqual([f['fact_id'] for f in view[0]['facts']], [f['fact_id'] for f in evidence[0]['facts']])
        for full, slim in zip(evidence[0]['facts'], view[0]['facts']):
            self.assertEqual({k: v for k, v in full.items() if v not in ([], '')}, slim)
        self.assertEqual(view[0]['coverage']['P1'], {'unresolved': ['contact'], 'frame_ids': self.part['frames'][0:1] and
                                                     [self.part['frames'][0]['frame_id']]})
        self.assertIn('extract_rules', E.PROMPT_HASHES); self.assertIn('classify_view', E.PROMPT_HASHES)

    def test_smoke_requires_compact_json(self):
        import contextlib, io
        def server(pretty):
            def call(messages, max_tokens, schema):
                if schema.get('required') == ['answer']:
                    return dict(text='{"answer":"constrained"}', finish='stop', usage={}, latency=0)
                if schema.get('required') == ['a', 'b']:
                    obj = {'a': 'x', 'b': [1, 1]}
                    text = {'indented': json.dumps(obj, indent=2), 'compact': json.dumps(obj, separators=(',', ':')),
                            'one-line': json.dumps(obj), 'extra-spaces': '{"a":  "x", "b": [1,1]}'}[pretty]
                    return dict(text=text, finish='stop', usage={}, latency=0)
                return dict(text='{}', finish='length', usage={}, latency=0)
            return call
        with tempfile.TemporaryDirectory() as d:
            args = type('A', (), dict(arms_dir=Path(d)))
            for pretty, code in (('compact', 0), ('one-line', 0), ('indented', 1), ('extra-spaces', 1)):
                old = E.CALL; E.CALL = server(pretty)
                try:
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as done:
                        E.cmd_smoke(args)
                finally:
                    E.CALL = old
                self.assertEqual(done.exception.code, code)


class NotebookTests(unittest.TestCase):
    """Preview-mode checks of the template's idea-1 settings; nothing is executed in the cloud."""
    def setUp(self):
        nb = json.loads((ROOT / 'templates/qwen_benchmark_template.ipynb').read_text())
        self.code = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']

    def plan(self, **overrides):
        import contextlib, io
        ns = {}
        exec(self.code[0], ns); ns.update(overrides)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(self.code[1], ns)
        return ns

    def worker(self):
        import ast
        return ast.literal_eval(ast.parse(next(s for s in self.code if s.startswith('REMOTE_WORKER ='))).body[0].value)

    def worker_function(self, name):
        import ast
        node = next(n for n in ast.parse(self.worker()).body if isinstance(n, ast.FunctionDef) and n.name == name)
        ns = {'random': __import__('random')}  # the worker imports random at module level
        exec(compile(ast.Module(body=[node], type_ignores=[]), name, 'exec'), ns)
        return ns[name]

    def test_baseline_configuration_is_unchanged(self):
        ns = self.plan()
        self.assertNotIn('arms', ns['config']); self.assertEqual(ns['requests_planned'], 12)

    def test_option_validation_upload_list_and_estimate(self):
        ok = dict(ARMS=['evidence-c4'], ARMS_SCRIPTS_DIR=str(ROOT / 'scripts'))
        ns = self.plan(**ok)
        self.assertEqual(ns['config']['arms'], ['evidence-c4'])
        self.assertEqual({p.name for p in ns['arm_scripts']},
                         {'evidence_c4.py', 'c4_evidence.schema.json', 'start_server_evidence_c4.sh'})
        self.assertGreater(ns['arm_hours'], 0)
        for bad in [dict(ARMS=['4']), dict(ARMS=['1']), dict(ARMS=['1+4']), dict(ARMS='evidence-c4'),
                    dict(ARM_SPLIT='train'), dict(DEV_SESSIONS=0), dict(ARMS_SCRIPTS_DIR='/nonexistent')]:
            with self.assertRaises(ValueError, msg=bad):
                self.plan(**{**ok, **bad})

    def test_vm_user_and_compact_server_launch(self):
        import os
        old = {k: os.environ.get(k) for k in ('USER', 'LOGNAME')}
        try:
            self.plan(VM_USER='miles')
            self.assertEqual((os.environ['USER'], os.environ['LOGNAME']), ('miles', 'miles'))
            for bad in ('Miles', 'a b', 5):
                with self.assertRaises(ValueError):
                    self.plan(VM_USER=bad)
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        ns = self.plan(ARMS=['evidence-c4'], ARMS_SCRIPTS_DIR=str(ROOT / 'scripts'))
        self.assertIn('disable_any_whitespace', ns['config']['server'])
        launcher = next(s for s in self.code if s.startswith('REMOTE_WORKER ='))
        self.assertIn('bash arm_scripts/start_server_evidence_c4.sh', launcher)
        self.assertIn('bash kit/vm/start_server.sh qwen', launcher)  # baseline runs keep the kit's server
        script = (ROOT / 'scripts/start_server_evidence_c4.sh').read_text()
        kit_flags = ("--dtype bfloat16 --max-model-len 15000 --max-num-seqs 2 --gpu-memory-utilization 0.97",
                     "--enforce-eager --limit-mm-per-prompt '{\"image\": 48, \"video\": 0}' "
                     "--allowed-local-media-path /data --port 8000")
        for flags in kit_flags:
            self.assertIn(flags, script)
        self.assertIn('\'{"backend": "xgrammar", "disable_any_whitespace": true}\'', script)

    def test_worker_runs_only_evidence_c4_with_smoke_test_and_retry(self):
        worker = self.worker()
        compile(worker, 'worker', 'exec')
        self.assertIn("'evidence_c4.py', 'smoke'", worker)
        self.assertIn("'--retry-failed'", worker)
        for gone in ('arms_lib', 'make_arms', 'run_two_stage', 'out_arm-4', 'arm_conditions'):
            self.assertNotIn(gone, worker)

    def test_split_is_by_whole_sessions_and_reproducible(self):
        split = self.worker_function('arm_split')
        windows = {f'q{i:02d}': dict(session=f'S{i % 6}') for i in range(30)}
        c = dict(arm_split='dev', dev_sessions=2, seed=2026)
        dev = split(sorted(windows), windows, c); test = split(sorted(windows), windows, dict(c, arm_split='test'))
        self.assertEqual(split(sorted(windows), windows, c), dev)
        self.assertFalse({windows[q]['session'] for q in dev} & {windows[q]['session'] for q in test})
        self.assertEqual(len({windows[q]['session'] for q in dev}), 2); self.assertEqual(len(dev) + len(test), 30)
        self.assertEqual(split(['q01'], windows, dict(c, arm_split='all')), ['q01'])
        with self.assertRaises(ValueError):
            split(sorted(windows), windows, dict(c, dev_sessions=6))


if __name__ == '__main__':
    unittest.main()
