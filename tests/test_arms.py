"""Offline tests for the improvement arms: no network, GPU or course data."""
import importlib.util
import json
import re
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import arms_lib as L
import make_arms as M
import run_two_stage as R

spec = importlib.util.spec_from_file_location('analysis', ROOT / 'scripts/analyze_baseline.py')
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)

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


def unit(qid, cond, W, ids=('P1', 'P2')):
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


def all_units(windows):
    return [unit(q, c, W) for q, W in windows.items() for c in ('C0', 'C1', 'C2', 'C3', 'C4', 'C4g')]


def reply(text, finish='stop'):
    return {'choices': [{'message': {'content': text}, 'finish_reason': finish}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}


class GroundingTests(unittest.TestCase):
    def test_keeps_every_original_line_and_adds_rules(self):
        text = '\n'.join(context('C3'))
        g = L.ground_context(text)
        for line in context('C3'):
            self.assertIn(line, g)
        self.assertIn('not a violation by itself', g)
        self.assertIn('frames show', g)
        self.assertIn("observer's notes", L.ground_context(text, 'notes'))

    def test_phase_only_and_unknown_lines(self):
        g = L.ground_context('Surgical phase: surgery')
        self.assertNotIn('Where each labeled person', g)
        with self.assertRaises(ValueError):
            L.ground_context('Surgical phase: x\nsomething else')

    def test_grounded_unit_single_and_chunked(self):
        for W in (3, 32):
            u = unit('q1', 'C3', W); g = L.grounded_unit(u)
            self.assertEqual(g['custom_id'], 'q1|C3'); self.assertEqual(g['arm'], '4')
            self.assertIn('not a violation by itself', L.context_items(g)[0]['text'])
            self.assertNotIn('not a violation by itself', L.context_items(u)[0]['text'])  # original unchanged
            self.assertEqual(L.question_text(g), L.question_text(u))
        with self.assertRaises(ValueError):
            L.grounded_unit(unit('q1', 'C0', 3))

    def test_grounded_single_unit_keeps_frames_and_order(self):
        u = unit('q1', 'C3', 3); g = L.grounded_unit(u)
        a, b = u['messages'][1]['content'], g['messages'][1]['content']
        self.assertEqual(len(a), len(b)); self.assertEqual(a[:-2], b[:-2]); self.assertEqual(a[-1], b[-1])


class ExtractionTests(unittest.TestCase):
    def test_single_unit_has_frames_and_no_context(self):
        x = L.extraction_unit(unit('q1', 'C0', 8))
        self.assertEqual(len(x['parts']), 1)
        content = x['parts'][0]['messages'][1]['content']
        self.assertEqual(sum(c['type'] == 'image_url' for c in content), 40)
        self.assertIn('P1, P2', content[-1]['text']); self.assertIn('between 0 and 8', content[-1]['text'])
        self.assertNotIn('Surgical phase', json.dumps(x))

    def test_chunked_unit_has_four_parts_with_absolute_times(self):
        x = L.extraction_unit(unit('q1', 'C0', 32))
        self.assertEqual([(p['a'], p['b']) for p in x['parts']], [(0, 8), (8, 16), (16, 24), (24, 32)])
        self.assertIn('between 24 and 32', x['parts'][3]['messages'][1]['content'][-1]['text'])
        with self.assertRaises(ValueError):
            L.extraction_unit(unit('q1', 'C3', 3))

    def test_fact_validation(self):
        ok = '{"P1": [], "P2": [{"fact": "pass", "with": "P1", "front_to_back": "yes", "seen": "yes", "start_s": 1, "end_s": 2}]}'
        self.assertEqual(L.valid_facts(ok, ['P1', 'P2'], 0, 3)['P2'][0]['with'], 'P1')
        bad = ['{"P1": []}',
               '{"P1": [], "P2": [{"fact": "dance", "seen": "yes", "start_s": 1, "end_s": 2}]}',
               '{"P1": [], "P2": [{"fact": "near_sterile", "seen": "no", "start_s": 1, "end_s": 2}]}',
               '{"P1": [], "P2": [{"fact": "near_sterile", "seen": "yes", "start_s": 2, "end_s": 1}]}',
               '{"P1": [], "P2": [{"fact": "near_sterile", "seen": "yes", "start_s": 1, "end_s": 9}]}',
               '{"P1": [], "P2": [{"fact": "pass", "with": "P2", "front_to_back": "yes", "seen": "yes", "start_s": 1, "end_s": 2}]}',
               'no json']
        for text in bad:
            self.assertIsNone(L.valid_facts(text, ['P1', 'P2'], 0, 3), text)
        edge = '{"P1": [{"fact": "near_sterile", "seen": "unknown", "start_s": 7.98, "end_s": 16.02}], "P2": []}'
        self.assertEqual(L.valid_facts(edge, ['P1', 'P2'], 8, 16)['P1'][0]['end_s'], 16)

    def test_notes_render_missing_parts(self):
        notes = L.render_notes(['P1'], [dict(a=0, b=8, facts={'P1': []}), dict(a=8, b=16, facts=None)])
        self.assertIn('P1: nothing noted', notes); self.assertIn('unavailable', notes)


class DecisionTests(unittest.TestCase):
    def test_plans_use_original_or_grounded_context_and_no_images(self):
        c0, c4 = unit('q1', 'C0', 3), unit('q1', 'C4', 3)
        p1, p14 = L.decision_plan(c4, c0, '1'), L.decision_plan(c4, c0, '1+4')
        self.assertEqual(p1['context'], '\n'.join(context('C4')))
        self.assertIn("observer's notes", p14['context']); self.assertIn(C3['P2'], p14['context'])
        self.assertEqual(p1['system_suffix'], '\nCOMMENTARY')
        msgs = L.decision_messages(p14, 'NOTES')
        self.assertTrue(msgs[0]['content'].endswith('COMMENTARY'))
        self.assertNotIn('image_url', json.dumps(msgs))
        self.assertEqual(msgs[1]['content'][-1]['text'], L.question_text(c4))
        with self.assertRaises(ValueError):
            L.decision_plan(c0, c0, '1+4')


class MakeArmsTests(unittest.TestCase):
    def test_counts_and_validation(self):
        units = all_units({'q1': 3, 'q2': 8, 'q3': 32})
        arm4, ext, plans, man = M.build(units, ['4', '1', '1+4'], ['C3', 'C4'])
        self.assertEqual((len(arm4), len(ext), len(plans)), (6, 3, 12))
        self.assertEqual(man['counts']['expected_out_arm-1+4'], 6)
        arm4, ext, plans, _ = M.build(units, ['4'], ['C3'], qids=['q2'])
        self.assertEqual((len(arm4), len(ext), len(plans)), (1, 0, 0))
        for args in [(['5'], ['C3']), (['4'], ['C0']), (['4'], ['C3'], ['nope'])]:
            with self.assertRaises(ValueError):
                M.build(units, *args)
        with self.assertRaises(ValueError):
            M.build(units + [unit('q1', 'C3', 3)], ['4'], ['C3'])


class TwoStageTests(unittest.TestCase):
    def run_pipeline(self, fake):
        units = all_units({'q1': 3, 'q3': 32})
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _, ext, plans, _ = M.build(units, ['1', '1+4'], ['C3'])
            M.write_jsonl(d / 'extract_units.jsonl', ext); M.write_jsonl(d / 'decision_plans.jsonl', plans)
            old = R.CALL; R.CALL = fake
            try:
                R.run(d, d, workers=1)
                R.run(d, d, workers=1)  # resume: nothing is redone
            finally:
                R.CALL = old
            return {arm: R.read_jsonl(d / f'out_arm-{arm}.jsonl') for arm in ('1', '1+4')}, R.read_jsonl(d / 'facts.jsonl')

    def test_end_to_end_rows_are_scored_by_the_existing_analysis(self):
        calls = []

        def fake(messages, max_tokens):
            calls.append(messages)
            last = messages[-1]['content'][-1]['text'] if isinstance(messages[-1]['content'], list) else ''
            if 'Do not classify' in last:
                a = float(re.search(r'both between (\S+) and', last).group(1))
                return reply('{"P1": [], "P2": [{"fact": "enter_sterile", "seen": "yes", "start_s": %s, "end_s": %s}]}'
                             % (a + 1, a + 2))
            return reply('{"P1": {"class": "E", "start_s": null, "end_s": null}, "P2": {"class": "C", "start_s": 1.0, "end_s": 2.0}}')
        outs, facts = self.run_pipeline(fake)
        self.assertEqual(len(facts), 2)                      # one extraction per window, shared by both arms
        self.assertEqual(len(calls), 1 + 4 + 2 * 2)           # 1 + 4 extraction parts, then 2 arms x 2 windows
        windows = {'q1': {'W': 3, 'ids': ['P1', 'P2'], 'gold': {'P1': 'E', 'P2': 'C'}},
                   'q3': {'W': 32, 'ids': ['P1', 'P2'], 'gold': {'P1': 'E', 'P2': 'C'}}}
        gold = {q: {'P2': [[1.0, 2.0]]} for q in windows}
        for arm, rows in outs.items():
            self.assertEqual({r['custom_id'] for r in rows}, {'q1|C3', 'q3|C3'})
            self.assertTrue(all(r['arm'] == arm and 'error' not in r for r in rows))
            people, units, _ = A.evaluate(rows, windows, gold, ['C3'])
            self.assertEqual(A.summary(people, units)['accuracy'], 1)

    def test_failed_extraction_is_invalid_not_no_violation(self):
        def fake(messages, max_tokens):
            last = messages[-1]['content']
            if isinstance(last, str) or 'Do not classify' in last[-1]['text']:
                return reply('not json')
            return reply('{"P1": {"class": "E", "start_s": null, "end_s": null}, "P2": {"class": "E", "start_s": null, "end_s": null}}')
        outs, facts = self.run_pipeline(fake)
        self.assertTrue(all(p['retried'] and p['facts'] is None for f in facts for p in f['parts']))
        row = next(r for r in outs['1'] if r['qid'] == 'q1')
        self.assertEqual(row['error'], 'extraction_failed')
        people, units, _ = A.evaluate([row], {'q1': {'W': 3, 'ids': ['P1', 'P2'], 'gold': {'P1': 'E', 'P2': 'E'}}},
                                      {}, ['C3'])
        self.assertEqual({p['prediction'] for p in people}, {'INVALID'})

    def test_truncated_extraction_is_retried(self):
        state = {'n': 0}

        def fake(messages, max_tokens):
            state['n'] += 1
            return reply('{"P1": [], "P2": []}', 'length' if state['n'] == 1 else 'stop')
        old = R.CALL; R.CALL = fake
        try:
            acc = {}; _, parsed, _ = R.ask([{'role': 'user', 'content': 'x'}],
                                           lambda t: L.valid_facts(t, ['P1', 'P2'], 0, 3), 'again', acc, 10)
        finally:
            R.CALL = old
        self.assertTrue(acc['retried']); self.assertEqual(parsed, {'P1': [], 'P2': []})


class SplitTests(unittest.TestCase):
    def test_whole_sessions_reproducible(self):
        sel = [dict(qid=f'q{i}', session=f'S{i % 6}') for i in range(30)]
        dev, test = L.split_sessions(sel, 2, 2026)
        self.assertEqual(L.split_sessions(sel, 2, 2026), (dev, test))
        sessions = lambda qs: {r['session'] for r in sel if r['qid'] in qs}
        self.assertEqual(len(sessions(dev)), 2); self.assertFalse(sessions(dev) & sessions(test))
        self.assertEqual(len(dev) + len(test), 30)
        for n in (0, 6, True):
            with self.assertRaises(ValueError):
                L.split_sessions(sel, n, 1)


class NotebookArmTests(unittest.TestCase):
    """Preview-mode checks of the template's arm settings; nothing is executed in the cloud."""
    def setUp(self):
        import ast, contextlib, io, subprocess
        from unittest.mock import patch
        self.ast, self.contextlib, self.io, self.subprocess, self.patch = ast, contextlib, io, subprocess, patch
        nb = json.loads((ROOT / 'templates/qwen_benchmark_template.ipynb').read_text())
        self.code = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']

    def plan(self, **overrides):
        ns = {}
        exec(self.code[0], ns); ns.update(overrides)
        with self.contextlib.redirect_stdout(self.io.StringIO()):
            exec(self.code[1], ns)
        return ns

    def test_baseline_configuration_is_unchanged(self):
        ns = self.plan()
        self.assertNotIn('arms', ns['config'])
        self.assertEqual(ns['requests_planned'], 12)

    def test_arm_configuration_validation_and_estimate(self):
        ok = dict(ARMS=['4', '1', '1+4'], ARM_CONDITIONS=['C3', 'C4'], ARMS_SCRIPTS_DIR=str(ROOT / 'scripts'))
        ns = self.plan(**ok)
        self.assertEqual(ns['config']['arms'], ['4', '1', '1+4'])
        self.assertEqual(ns['config']['arm_conditions'], ['C3', 'C4'])
        full = self.plan(**ok, RUN_FULL_DATASET=True, TERMINATION_ACTION='STOP', SPOT_VM_USD_PER_HOUR=0.40,
                         BUDGET_USD=100, VM_MAX_MINUTES=360)
        self.assertTrue(20 < full['arm_hours'] < 60, full['arm_hours'])
        bad = [dict(ARMS=['5']), dict(ARMS=['4', '4']), dict(ARMS='4'), dict(ARM_CONDITIONS=['C0']),
               dict(ARM_CONDITIONS=[]), dict(ARM_SPLIT='train'), dict(DEV_SESSIONS=0),
               dict(ARMS_SCRIPTS_DIR='/nonexistent')]
        for override in bad:
            with self.assertRaises(ValueError, msg=override):
                self.plan(**{**ok, **override})

    def test_generated_sources_compile_and_upload_arm_scripts(self):
        ns = {}
        commands = []
        with self.contextlib.redirect_stdout(self.io.StringIO()):
            with self.patch.object(self.subprocess, 'run', side_effect=AssertionError('Cloud called')):
                exec(self.code[0], ns); ns.update(ARMS=['4', '1+4'], ARMS_SCRIPTS_DIR=str(ROOT / 'scripts'))
                exec(self.code[1], ns)
        generated = []
        ns['remote_python'] = lambda source, capture=False: generated.append(source) or ''
        ns['ssh'] = lambda *args, **kwargs: ''
        ns['cloud'] = lambda args, capture=False: commands.append(list(map(str, args))) or ''
        with self.contextlib.redirect_stdout(self.io.StringIO()):
            for source in self.code[2:]:
                exec(source, ns)
        for source in generated:
            compile(source, '<remote-python>', 'exec')
        compile(ns['REMOTE_WORKER'], '<worker>', 'exec')
        uploads = [c for c in commands if c[:3] == ['gcloud', 'compute', 'scp'] and any('arm_scripts' in x for x in c)]
        self.assertEqual(len(uploads), 1)
        self.assertTrue(any(x.endswith('run_two_stage.py') for x in uploads[0]))

    def test_worker_split_uses_whole_kit_sessions(self):
        tree = self.ast.parse(next(s for s in self.code if s.startswith('REMOTE_WORKER =')))
        worker = self.ast.literal_eval(tree.body[0].value)
        node = next(n for n in self.ast.parse(worker).body if isinstance(n, self.ast.FunctionDef) and n.name == 'arm_split')
        ns = {}
        exec(compile(self.ast.Module(body=[node], type_ignores=[]), '<split>', 'exec'), ns)
        windows = {f'q{i:02d}': dict(session=f'S{i % 6}') for i in range(30)}
        c = dict(arm_split='dev', dev_sessions=2, seed=2026)
        dev = ns['arm_split'](sorted(windows), windows, c)
        test = ns['arm_split'](sorted(windows), windows, dict(c, arm_split='test'))
        self.assertFalse(set(dev) & set(test)); self.assertEqual(len(dev) + len(test), 30)
        # A smaller selection keeps the same session split.
        few = ns['arm_split'](sorted(windows)[:6], windows, c)
        self.assertEqual(set(few), set(dev) & set(sorted(windows)[:6]))
        self.assertEqual(ns['arm_split'](['q01'], windows, dict(c, arm_split='all')), ['q01'])


if __name__ == '__main__':
    unittest.main()
