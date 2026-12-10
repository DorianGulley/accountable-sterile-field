import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('recovery',Path(__file__).resolve().parents[1]/'scripts/qwen_output_recovery.py')
R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)

class RecoveryTests(unittest.TestCase):
    def test_quarantines_only_invalid_tail_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'out.jsonl'
            first=b'{"custom_id":"a","text":"unchanged"}\n'
            raw=first+b'{"custom_id":"b","text":"truncated\x00\x00'
            path.write_bytes(raw)
            report=R.repair_interrupted_tail(path,{'a','b'})
            self.assertEqual(Path(report['backup']).read_bytes(),raw)
            self.assertEqual(path.read_bytes(),first)
            self.assertEqual(report['saved_rows'],1)
            self.assertEqual(report['quarantined_records'],1)
            self.assertFalse(R.repair_interrupted_tail(path,{'a','b'})['repaired'])

    def test_internal_corruption_is_never_silently_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'out.jsonl';raw=b'broken\n{"custom_id":"a"}\n';path.write_bytes(raw)
            with self.assertRaises(RuntimeError):R.repair_interrupted_tail(path,{'a'})
            self.assertEqual(path.read_bytes(),raw)

    def test_valid_last_record_without_newline_is_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'out.jsonl';raw=b'{"custom_id":"a"}';path.write_bytes(raw)
            report=R.repair_interrupted_tail(path,{'a'})
            self.assertEqual(path.read_bytes(),raw+b'\n')
            self.assertEqual(report['quarantined_records'],0)

    def test_duplicate_or_unexpected_ids_are_not_repaired(self):
        for raw in [b'{"custom_id":"a"}\n{"custom_id":"a"}\n', b'{"custom_id":"unknown"}\n']:
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'out.jsonl';path.write_bytes(raw)
                with self.assertRaises(RuntimeError):R.repair_interrupted_tail(path,{'a'})
                self.assertEqual(path.read_bytes(),raw)

if __name__=='__main__':unittest.main()
