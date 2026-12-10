"""Offline tests: no credentials, network calls or paid infrastructure."""
import ast
import contextlib
import io
import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

NOTEBOOK = Path(__file__).resolve().parents[1] / 'templates/qwen_benchmark_template.ipynb'
NB = json.loads(NOTEBOOK.read_text())
CODE = [c['source'] for c in NB['cells'] if c['cell_type']=='code']
REMOTE_CELL = next(s for s in CODE if s.startswith('REMOTE_WORKER ='))
REMOTE = ast.literal_eval(ast.parse(REMOTE_CELL).body[0].value)
select_node = next(n for n in ast.parse(REMOTE).body if isinstance(n,ast.FunctionDef) and n.name=='select_windows')
import random
NS={'random':random}
exec(compile(ast.Module(body=[select_node], type_ignores=[]),'<selection>','exec'),NS)
select=NS['select_windows']

class NotebookTests(unittest.TestCase):
    def test_all_python_cells_compile(self):
        for i,source in enumerate(CODE): compile(source,str(i),'exec')
        compile(REMOTE,'remote-worker','exec')

    def test_run_all_preview_never_executes_subprocess(self):
        ns={}
        with patch.object(subprocess,'run',side_effect=AssertionError('Preview executed a process')):
            with contextlib.redirect_stdout(io.StringIO()):
                for s in CODE: exec(compile(s,'<notebook>','exec'),ns)
        self.assertEqual(ns['counts'],{3:2,8:0,32:0})
        self.assertEqual(ns['requests_planned'],12)
        self.assertFalse(ns['EXECUTE_CLOUD'])
        self.assertFalse(ns['run_dir'].exists())

    def fixture(self):
        return {f'q{w}-{n}':dict(W=w,gold={'P1':'B' if n%2 else 'E'})
                for w in (3,8,32) for n in range(8)}

    def test_default_is_two_short_windows_with_both_labels(self):
        w=self.fixture(); qs=select(w,{'3':2,'8':0,'32':0},2026)
        self.assertEqual(len(qs),2)
        self.assertEqual({w[q]['W'] for q in qs},{3})
        self.assertEqual({w[q]['gold']['P1'] for q in qs},{'B','E'})
        self.assertEqual(qs,select(w,{'3':2,'8':0,'32':0},2026))

    def test_mixed_and_full_counts(self):
        w=self.fixture()
        self.assertEqual(len(select(w,{'3':2,'8':3,'32':1},1)),6)
        self.assertEqual(set(select(w,{'3':None,'8':None,'32':None},1)),set(w))
        self.assertEqual(len(select(w,{'3':0,'8':None,'32':0},1)),8)

    def test_empty_invalid_and_overlarge_counts_rejected(self):
        for counts in [{'3':0,'8':0,'32':0},{'3':-1,'8':0,'32':0},
                       {'3':9,'8':0,'32':0},{'3':True,'8':0,'32':0}]:
            with self.assertRaises(ValueError): select(self.fixture(),counts,1)

    def plan(self, **overrides):
        ns = {}
        exec(CODE[0], ns)
        ns.update(overrides)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(CODE[1], ns)
        return ns

    def test_cost_guard_and_full_mode_require_explicit_changes(self):
        sample = self.plan(SPOT_VM_USD_PER_HOUR=0.50)
        self.assertLess(sample['estimate'], 1)
        with self.assertRaises(ValueError):
            self.plan(RUN_FULL_DATASET=True)
        with self.assertRaises(ValueError):
            self.plan(RUN_FULL_DATASET=True, TERMINATION_ACTION='STOP',
                      SPOT_VM_USD_PER_HOUR=0.50)
        full = self.plan(RUN_FULL_DATASET=True, TERMINATION_ACTION='STOP',
                         SPOT_VM_USD_PER_HOUR=0.50, BUDGET_USD=25,
                         VM_MAX_MINUTES=360, WORKERS=4)
        self.assertEqual(full['requests_planned'], 17040)

    def test_live_mode_requires_configuration_before_cloud_calls(self):
        with patch.object(subprocess, 'run', side_effect=AssertionError('Cloud called')):
            with self.assertRaises(ValueError):
                self.plan(EXECUTE_CLOUD=True)

    def worker_helpers(self):
        nodes = [n for n in ast.parse(REMOTE).body if isinstance(n, ast.FunctionDef)
                 and n.name in {'rebase_image_urls', 'load_validator'}]
        ns = {'Path': Path, 'json': json, 'ast': ast}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<helpers>', 'exec'), ns)
        return ns

    def test_v2_image_paths_include_single_and_chunked_units(self):
        rebase = self.worker_helpers()['rebase_image_urls']
        image = lambda: {'type': 'image_url', 'image_url': {
            'url': 'file:///data/pkg/frames/q0001/f000.jpg'}}
        units = [{'messages': [{'content': [image()]}]},
                 {'chunks': [{'frames': [image()]}]}]
        pkg = Path('/data/runs/test-v2/pkg')
        rebase(units, pkg)
        for img in (units[0]['messages'][0]['content'][0],
                    units[1]['chunks'][0]['frames'][0]):
            self.assertEqual(img['image_url']['url'],
                             'file:///data/runs/test-v2/pkg/frames/q0001/f000.jpg')
        for url in ('https://example.com/image.jpg', 'file:///data/pkg/frames/../x'):
            with self.assertRaises(ValueError):
                rebase({'type': 'image_url', 'image_url': {'url': url}}, pkg)

    def test_validator_loads_helper_without_running_runner(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            runner = Path(directory) / 'run_units.py'
            runner.write_text("def first_obj(text): return json.loads(text)\n"
                              "def valid(text, ids, W): return first_obj(text)\n"
                              "raise AssertionError('Runner imported')\n")
            valid = self.worker_helpers()['load_validator'](runner)
            self.assertEqual(valid('{"P1": "E"}', ['P1'], 3), {'P1': 'E'})

    def test_generated_remote_python_and_launcher_syntax(self):
        ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.object(subprocess, 'run', side_effect=AssertionError('Cloud called')):
                for source in CODE[:2]: exec(source, ns)
        generated = []
        ns['remote_python'] = lambda source, capture=False: generated.append(source) or ''
        ns['ssh'] = lambda *args, **kwargs: ''
        with contextlib.redirect_stdout(io.StringIO()):
            for source in CODE[2:]: exec(source, ns)
        self.assertGreaterEqual(len(generated), 3)
        for source in generated: compile(source, '<remote-python>', 'exec')
        subprocess.run(['bash', '-n'], input=ns['launcher'], text=True, check=True)
        self.assertIn('bash kit/vm/vm_setup.sh', ns['launcher'])
        self.assertIn('bash kit/vm/start_server.sh qwen', ns['launcher'])

    def test_actual_kit_inventory_when_available(self):
        import tarfile,pickle
        archive=NOTEBOOK.parents[1] / 'notebooks/qwen_benchmark_runs/sample-001/student_kit_v2.tgz'
        if not archive.exists(): self.skipTest('Optional course kit is not present')
        try: import pandas
        except ImportError: self.skipTest('Optional pandas is not present')
        with tarfile.open(archive) as t:
            windows=pickle.load(t.extractfile('./data/inputs_full_min0.4.pkl'))
        qs=select(windows,{'3':2,'8':0,'32':0},2026)
        self.assertEqual(len(qs),2)
        self.assertEqual({windows[q]['W'] for q in qs},{3})
        self.assertEqual({any(v!='E' for v in windows[q]['gold'].values()) for q in qs},{True,False})
        self.assertEqual(len(select(windows,{'3':None,'8':None,'32':None},2026)),2840)

if __name__=='__main__': unittest.main()
