"""Offline checks for the full notebook's supervision and submission workflow."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

S = module('qwen_full_supervisor')
U = module('qwen_full_upload')
C = dict(vm='qwen-full-v2', project='example', zone='us-west1-a', remote_dir='/data/runs/full-v2-001')

class SupervisorTests(unittest.TestCase):
    def test_stopped_vm_restarts_with_ceiling(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(S,'command',return_value='TERMINATED') as command:
            root = Path(directory)
            self.assertEqual(S.cycle(C,root,2,2),('start_limit',2))
            self.assertEqual(command.call_count,1)
            self.assertEqual(S.cycle(C,root,1,2),('restarting',2))
            self.assertIn('start',command.call_args.args[0])

    def test_finished_stopped_vm_is_not_restarted(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(S,'command',return_value='TERMINATED') as command:
            root=Path(directory);(root/'results').mkdir()
            (root/'results/status.json').write_text('{"stage":"complete"}')
            self.assertEqual(S.cycle(C,root,1,12),('complete',1))
            self.assertEqual(command.call_count,1)

    def test_active_job_backed_up_without_duplicate_launch(self):
        with patch.object(S,'command',return_value='RUNNING'), patch.object(S,'inspect_remote',return_value={'busy':True,'status':{'stage':'inference'}}), patch.object(S,'snapshot') as snapshot, patch.object(S,'remote_python') as remote:
            self.assertEqual(S.cycle(C,Path('/tmp/test'),0,12),('inference',0))
            snapshot.assert_called_once();remote.assert_not_called()

    def test_interrupted_job_relaunched(self):
        with patch.object(S,'command',return_value='RUNNING'), patch.object(S,'inspect_remote',return_value={'busy':False,'status':{'stage':'build'}}), patch.object(S,'snapshot'), patch.object(S,'remote_python') as remote:
            self.assertEqual(S.cycle(C,Path('/tmp/test'),0,12),('launched',0))
            compile(remote.call_args.args[1],'<remote-launch>','exec')

    def test_complete_and_failed_jobs_backed_up_and_stopped(self):
        for stage in ('complete','failed','needs_review'):
            with patch.object(S,'command',return_value='RUNNING') as command, patch.object(S,'inspect_remote',return_value={'busy':False,'status':{'stage':stage}}), patch.object(S,'snapshot') as snapshot:
                self.assertEqual(S.cycle(C,Path('/tmp/test'),0,12),(stage,0))
                snapshot.assert_called_once();self.assertIn('stop',command.call_args.args[0])

    def test_terminal_status_waits_for_lock_release_before_exit(self):
        for stage in ('complete','failed','needs_review'):
            with patch.object(S,'command',return_value='RUNNING') as command, patch.object(S,'inspect_remote',return_value={'busy':True,'status':{'stage':stage}}), patch.object(S,'snapshot') as snapshot:
                self.assertEqual(S.cycle(C,Path('/tmp/test'),0,12),('finishing:'+stage,0))
                snapshot.assert_called_once();self.assertEqual(command.call_count,1)

    def test_supervisor_survives_command_timeout_and_reports_startup(self):
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'config.json';path.write_text(json.dumps(C))
            with patch.object(sys,'argv',['supervisor',str(path)]), patch.object(S,'cycle',side_effect=[subprocess.TimeoutExpired(['gcloud'],120),('complete',0)]) as cycle, patch.object(S.time,'sleep'),contextlib.redirect_stdout(io.StringIO()) as output:
                S.main()
            self.assertEqual(cycle.call_count,2)
            self.assertIn('Supervisor started',output.getvalue())
            self.assertIn('Retryable',output.getvalue())
            self.assertFalse((root/'supervisor.pid').exists())

    def test_snapshot_flattens_manifest_and_rejects_paths(self):
        import tarfile
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'test.tgz'
            with tarfile.open(archive,'w:gz') as tar:
                info=tarfile.TarInfo('manifest.csv');payload=b'qid\nq1\n';info.size=len(payload);tar.addfile(info,io.BytesIO(payload))
            S.extract_snapshot(archive,root/'results')
            self.assertTrue((root/'results/manifest.csv').exists())
            with tarfile.open(archive,'w:gz') as tar:
                info=tarfile.TarInfo('../escape');info.size=1;tar.addfile(info,io.BytesIO(b'x'))
            with self.assertRaises(ValueError):S.extract_snapshot(archive,root/'results')

class SubmissionTests(unittest.TestCase):
    def fixture(self,root):
        result=root/'results';result.mkdir()
        (root/'config.json').write_text(json.dumps(C))
        (result/'config.json').write_text(json.dumps(C))
        (result/'status.json').write_text('{"stage":"complete","invalid_or_error_rows":0}')
        selection=[dict(qid=f'q{i:04}') for i in range(2840)]
        (result/'selection.json').write_text(json.dumps(selection))
        (result/'manifest.csv').write_text('qid\n'+''.join(r['qid']+'\n' for r in selection))
        for name in ('run.log','vllm.log','build.log','environment.txt'):(result/name).write_text('test')
        rows=[dict(custom_id=r['qid']+'|'+c,finish='stop') for r in selection for c in ('C0','C1','C2','C3','C4','C4g')]
        (result/'out_qwen_bf16.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return result

    def reviewed_fixture(self, root):
        result=self.fixture(root)
        output=result/'out_qwen_bf16.jsonl'
        rows=[json.loads(line) for line in output.read_text().splitlines()]
        rows[0]['invalid_parts']=1
        rows[1]['text']='{"P1":{"class":"E","start_s":1,"end_s":2}}'
        output.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        (result/'status.json').write_text('{"stage":"needs_review","invalid_or_error_rows":2}')
        review=root/'review';review.mkdir()
        report=dict(total_units=17040,affected_units=2,source_sha256=U.digest(output),
                    counts_by_reason={'invalid_intermediate_part':1,'invalid_final_answer':1},
                    records=[dict(custom_id=rows[0]['custom_id'],source_line=1,reasons=['invalid_intermediate_part'],final_issues=[]),
                             dict(custom_id=rows[1]['custom_id'],source_line=2,reasons=['invalid_final_answer'],final_issues=['P1: class E requires null times'])])
        (review/'malformed_responses.json').write_text(json.dumps(report))
        (review/'malformed_responses.md').write_text('Reviewed format failures, retained unchanged.')
        return result

    def test_reviewed_format_failures_allowed_but_stale_review_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=self.reviewed_fixture(root)
            self.assertEqual(U.validate_results(root),result)
            with (result/'out_qwen_bf16.jsonl').open('a') as stream:stream.write(' ')
            with self.assertRaises(ValueError):U.validate_results(root)

    def test_needs_review_requires_report_and_api_errors_still_block(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=self.reviewed_fixture(root)
            (root/'review/malformed_responses.json').unlink()
            with self.assertRaises(FileNotFoundError):U.validate_results(root)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=self.reviewed_fixture(root)
            output=result/'out_qwen_bf16.jsonl';rows=[json.loads(line) for line in output.read_text().splitlines()]
            rows[0]['error']='Request failed';output.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with self.assertRaisesRegex(ValueError,'request errors'):U.validate_results(root)

    def test_validate_only_never_uploads(self):
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.reviewed_fixture(root)
            with patch.object(sys,'argv',['upload',str(root),'--validate-only']),patch.object(subprocess,'check_output',side_effect=AssertionError('Network call')),contextlib.redirect_stdout(io.StringIO()) as output:
                U.main()
            self.assertIn('2 reviewed format failures retained',output.getvalue())
            self.assertFalse((root/'upload_receipt.json').exists())

    def test_complete_result_validation_and_missing_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=self.fixture(root)
            self.assertEqual(U.validate_results(root),result)
            (result/'manifest.csv').unlink()
            with self.assertRaises(ValueError):U.validate_results(root)

    def test_duplicate_units_rejected_even_with_expected_line_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=self.fixture(root);p=result/'out_qwen_bf16.jsonl';lines=p.read_text().splitlines();lines[-1]=lines[0];p.write_text('\n'.join(lines)+'\n')
            with self.assertRaises(ValueError):U.validate_results(root)

    def test_upload_checksums_and_completion_precede_receipt(self):
        import base64, hashlib, sys
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.reviewed_fixture(root);remote={};uploads=[]
            def fake_cloud(args,**kwargs):
                self.assertEqual(args[:2],['gcloud','storage'])
                if args[2]=='cp':
                    remote[args[4]]=Path(args[3]).read_bytes();uploads.append(args[4]);return ''
                if args[2:4]==['objects','describe']:
                    value=base64.b64encode(hashlib.md5(remote[args[4]]).digest()).decode()
                    return json.dumps({'md5_hash':value})
                if args[2]=='cat':return remote[args[3]].decode()
                raise AssertionError(args)
            with patch.object(sys,'argv',['upload',str(root),'--team','test-team']), patch.object(subprocess,'check_output',side_effect=fake_cloud),contextlib.redirect_stdout(io.StringIO()):
                U.main()
            receipt=U.verify_receipt(root)
            self.assertTrue(uploads[-1].endswith('/UPLOAD_COMPLETE.json'))
            self.assertTrue(any(uri.endswith('/manifest.csv') for uri in uploads))
            self.assertEqual(receipt['uri'],uploads[-1])
            self.assertTrue(any(uri.endswith('/malformed_responses.json') for uri in uploads))
            self.assertTrue(any(uri.endswith('/malformed_responses.md') for uri in uploads))
            self.assertEqual(json.loads(remote[uploads[-1]])['reviewed_format_failure_units'],2)

    def test_receipt_blocks_deletion_after_files_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);result=self.fixture(root);p=result/'run.log'
            receipt=dict(verified=True,uri='gs://example/UPLOAD_COMPLETE.json',config_sha256=U.digest(root/'config.json'),files_sha256={'run.log':U.digest(p)})
            (root/'upload_receipt.json').write_text(json.dumps(receipt));U.verify_receipt(root)
            p.write_text('changed')
            with self.assertRaises(ValueError):U.verify_receipt(root)

class NotebookTests(unittest.TestCase):
    def test_full_copy_preview_and_protocol(self):
        path=ROOT/'notebooks/qwen_full_baseline_v2.ipynb'
        if not path.exists():self.skipTest('Ignored local working notebook absent')
        nb=json.loads(path.read_text());ns={}
        with patch.object(subprocess,'run',side_effect=AssertionError('Cloud command in preview')),patch.object(subprocess,'Popen',side_effect=AssertionError('Process in preview')),contextlib.redirect_stdout(io.StringIO()):
            for cell in nb['cells']:
                if cell['cell_type']=='code':
                    source=''.join(cell['source'])
                    exec(compile(source,'<full-copy>','exec'),ns)
                    if source.startswith('# EDIT THIS CELL'):
                        # A researcher may have saved live settings; test preview independently.
                        ns.update(EXECUTE_CLOUD=False,START_SUPERVISOR=False,RESUME_STOPPED_VM=False,
                                  UPLOAD_RESULTS=False,DELETE_VM=False)

        self.assertFalse(ns['EXECUTE_CLOUD']);self.assertEqual(ns['requests_planned'],17040)
        self.assertAlmostEqual(ns['estimate'],34.91076)
        self.assertEqual(ns['planning_hours'],55)
        self.assertIn('pip install -q vllm==0.31.0',ns['launcher'])
        subprocess.run(['bash','-n'],input=ns['launcher'],text=True,check=True)
        compile(ns['REMOTE_WORKER'],'<worker>','exec')
        self.assertIn('for duration in (32, 8, 3)',ns['REMOTE_WORKER'])
        self.assertIn("r['cond'] == 'C4g'",ns['REMOTE_WORKER'])
        deletion=next(''.join(c['source']) for c in nb['cells'] if ''.join(c['source']).startswith('if DELETE_VM:'))
        self.assertLess(deletion.index('verify_receipt'),deletion.index('"delete"'))

class WorkerIntegrationTests(unittest.TestCase):
    def test_three_c4g_smoke_units_gate_full_inference(self):
        import pickle
        path=ROOT/'notebooks/qwen_full_baseline_v2.ipynb'
        if not path.exists():self.skipTest('Ignored working notebook absent')
        nb=json.loads(path.read_text())
        source=next(''.join(c['source']) for c in nb['cells'] if ''.join(c['source']).startswith('REMOTE_WORKER ='))
        remote=ast.literal_eval(ast.parse(source).body[0].value)
        for smoke_issue in ('none', 'format', 'api'):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);kit=root/'kit';(kit/'vm').mkdir(parents=True);(kit/'data').mkdir()
                windows={f'q{w}':dict(W=w,ids=['P1'],gold={'P1':'E'},session='S1') for w in (3,8,32)}
                (kit/'data/inputs_full_min0.4.pkl').write_bytes(pickle.dumps(windows))
                (kit/'vm/run_units.py').write_text('def first_obj(text): return json.loads(text)\n'
                    'def valid(text, ids, W): return first_obj(text)\n')
                config=dict(C,counts={'3':None,'8':None,'32':None},seed=2026,workers=2,
                            model='Qwen/Qwen3-VL-8B-Instruct',kit_uri='gs://kit',frames_uri='gs://frames')
                (root/'config.json').write_text(json.dumps(config));ns={'__name__':'offline'};exec(remote,ns);invocations=[]
                def checked(args,**kwargs):
                    args=list(map(str,args))
                    if len(args)<2:return
                    if args[1].endswith('build_requests.py'):
                        pkg=root/'pkg';pkg.mkdir();rows=[]
                        for q,w in windows.items():
                            for cond in ('C0','C1','C2','C3','C4','C4g'):
                                rows.append(dict(custom_id=q+'|'+cond,qid=q,cond=cond,W=w['W'],ids=['P1'],
                                    messages=[{'type':'image_url','image_url':{'url':f'file:///data/pkg/frames/{q}/f000.jpg'}}]))
                        (pkg/'requests_qwen.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                    elif args[1].endswith('run_units.py'):
                        requests=[json.loads(line) for line in Path(args[2]).read_text().splitlines()]
                        invocations.append((Path(args[3]).name,requests))
                        self.assertEqual(kwargs['env']['MODEL_ID'],config['model'])
                        if Path(args[3]).name=='out_smoke.jsonl':
                            self.assertEqual([(r['W'],r['cond']) for r in requests],[(32,'C4g'),(8,'C4g'),(3,'C4g')])
                            self.assertEqual(args[-2:],['1','3'])
                        rows=[dict(custom_id=r['custom_id'],finish='stop',
                                   text='{"P1":{"class":"E","start_s":null,"end_s":null}}') for r in requests]
                        if Path(args[3]).name=='out_smoke.jsonl':
                            if smoke_issue=='format': rows[0]['invalid_parts']=1
                            if smoke_issue=='api': rows[0]['error']='Request failed'
                        Path(args[3]).write_text(''.join(json.dumps(r)+'\n' for r in rows))
                ns['checked']=checked
                with patch.object(ns['sys'],'argv',['worker',str(root)]),patch.object(ns['urllib'].request,'urlopen',return_value=io.BytesIO(json.dumps({'data':[{'id':config['model']}]}).encode())):
                    if smoke_issue=='api':
                        with self.assertRaises(RuntimeError):ns['main']()
                    else:ns['main']()
                status=json.loads((root/'status.json').read_text())
                self.assertEqual(status['stage'],'failed' if smoke_issue=='api' else 'complete')
                self.assertEqual(len(invocations),1 if smoke_issue=='api' else 2)
                if smoke_issue!='api':
                    report=json.loads((root/'smoke_validation.json').read_text())
                    self.assertTrue(report['operational_pass'])
                    self.assertEqual(len(report['model_output_warnings']),1 if smoke_issue=='format' else 0)


if __name__=='__main__':unittest.main()
