import json
from pathlib import Path
import sys
import tempfile
import types
import subprocess
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import launch_actor_full as L
import prepare_actor_cloud as P
import actor_cloud_checkpoint as C
import qwen_full_supervisor as S


class CloudPreparationTests(unittest.TestCase):
    def test_cli_missing_completion_marker_allows_spot_restart(self):
        missing=subprocess.CalledProcessError(1,['gcloud'],stderr='ERROR: (gcloud.storage.cat) The following URLs matched no objects or files:\ngs://test/cloud_completion.json')
        with tempfile.TemporaryDirectory() as tmp,patch.object(S,'command',side_effect=['TERMINATED',missing,'']) as command:
            config=dict(vm='vm',project='p',zone='z',cloud_final_checkpoint=True,artifact_bucket='gs://test')
            self.assertEqual(S.cycle(config,Path(tmp),0,100),('restarting',1))
            self.assertIn('start',command.call_args.args[0])

    def test_completion_marker_auth_failure_does_not_trigger_gpu_start(self):
        denied=subprocess.CalledProcessError(1,['gcloud'],stderr='Permission denied: 403')
        with patch.object(S,'command',side_effect=denied) as command:
            with self.assertRaises(subprocess.CalledProcessError):
                S.restore_cloud_completion(dict(cloud_final_checkpoint=True,artifact_bucket='gs://test'),Path('/unused'))
            self.assertEqual(command.call_count,1)

    def test_completed_cloud_run_does_not_restart_gpu(self):
        with patch.object(S,'command',return_value='TERMINATED') as command,patch.object(S,'restore_cloud_completion',return_value=True):
            self.assertEqual(S.cycle(dict(vm='vm',project='p',zone='z'),Path('/unused'),2,100),('complete',2))
            self.assertEqual(command.call_count,1)

    def test_cloud_snapshot_wrong_provenance_is_rejected_before_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'worker.py').write_text('frozen')
            with patch.object(S,'command',return_value=json.dumps(dict(stage='complete',worker_sha256='bad'))) as command:
                with self.assertRaisesRegex(ValueError,'provenance mismatch'):
                    S.restore_cloud_completion(dict(cloud_final_checkpoint=True,artifact_bucket='gs://test'),root)
                self.assertEqual(command.call_count,1)

    def test_upload_failure_never_self_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'config.json').write_text(json.dumps(dict(artifact_bucket='gs://test',self_stop_after_cloud_checkpoint=True)))
            (root/'status.json').write_text('{"stage":"complete","expected":1,"completed":1}')
            (root/'actor_contact_evidence.jsonl').write_text('{}\n')
            (root/'actor_inputs.json').write_text('{}');(root/'worker.py').write_text('frozen')
            with patch.object(C.subprocess,'run',side_effect=subprocess.CalledProcessError(1,['gcloud'])) as command:
                with self.assertRaises(subprocess.CalledProcessError):C.checkpoint(root)
                self.assertEqual(command.call_count,1)
                self.assertEqual(command.call_args.args[0][:3],['gcloud','storage','cp'])

    def test_failed_preparation_never_allocates_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'preparation_status.json').write_text('{"stage":"failed"}')
            with patch.object(L,'command') as command:
                with self.assertRaisesRegex(RuntimeError,'no GPU started'):L.main(root)
                command.assert_not_called()

    def test_mismatched_bundle_never_allocates_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,value in [('preparation_status.json',{'stage':'complete'}),('config.json',{}),('actor_inputs.json',{}),('bundle_receipt.json',{'actor_inputs.json':{'sha256':'incorrect'}})]:
                (root/name).write_text(json.dumps(value))
            with patch.object(L,'command') as command:
                with self.assertRaisesRegex(ValueError,'bundle mismatch'):L.main(root)
                command.assert_not_called()

    def test_count_mismatch_removes_credential_and_never_uploads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'config.json').write_text(json.dumps({'preparation_raw_dir':str(root/'raw')}))
            (root/'source_frames.json').write_text('{}')
            (root/'focused_manifest.json').write_text('[]')
            (root/'protocol.json').write_text('{"scope":{"eligible_queries":1}}')
            (root/'.source-read-token').write_text('test-credential')
            fake=types.SimpleNamespace(prepare=lambda r,q:(r/'actor_inputs.json').write_text('{"frames":[]}'))
            with patch.dict(sys.modules,preparer=fake),patch.object(P.subprocess,'run') as command:
                with self.assertRaisesRegex(ValueError,'Expected 1'):P.main(root)
                command.assert_not_called()
            self.assertFalse((root/'.source-read-token').exists())
            self.assertEqual(json.loads((root/'preparation_status.json').read_text())['stage'],'failed')


if __name__=='__main__':unittest.main()
