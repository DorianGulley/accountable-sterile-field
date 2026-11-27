import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('analysis', Path(__file__).resolve().parents[1] / 'scripts/analyze_baseline.py')
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


class BaselineAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.windows = {'q1': {'W': 3, 'ids': ['P1', 'P2'], 'gold': {'P1': 'A', 'P2': 'E'}}}
        self.intervals = {'q1': {'P1': [[0, 1]]}}

    def evaluate(self, text):
        rows = [{'qid': 'q1', 'cond': 'C0', 'text': text}]
        return A.evaluate(rows, self.windows, self.intervals, ['C0'])

    def test_parse_failure_is_not_credited_as_no_violation(self):
        people, units, _ = self.evaluate('broken')
        self.assertEqual([p['prediction'] for p in people], ['INVALID', 'INVALID'])
        m = A.summary(people, units)
        self.assertEqual(m['accuracy'], 0)
        self.assertEqual(m['violation_recall'], 0)
        self.assertEqual(m['invalid_class_rate'], 1)
        self.assertIsNone(m['violation_precision'])

    def test_timing_error_preserves_class_but_fails_localization(self):
        people, units, _ = self.evaluate('{"P1":{"class":"A","start_s":1,"end_s":1},"P2":{"class":"E","start_s":null,"end_s":null}}')
        m = A.summary(people, units)
        self.assertEqual(m['accuracy'], 1)
        self.assertEqual(m['invalid_final_rate'], 1)
        self.assertEqual(m['class_correct_r50'], 0)

    def test_wrong_type_is_detected_but_not_class_correct(self):
        people, units, failures = self.evaluate('{"P1":{"class":"B","start_s":0,"end_s":1},"P2":{"class":"E","start_s":null,"end_s":null}}')
        m = A.summary(people, units)
        self.assertEqual(m['violation_recall'], 1)
        self.assertEqual(m['class_recall_violators'], 0)
        self.assertEqual(failures[0]['reason'], 'wrong_violation_class')

    def test_missing_units_count_and_duplicates_fail(self):
        people, units, _ = A.evaluate([], self.windows, self.intervals, ['C0'])
        self.assertEqual(A.summary(people, units)['received_units'], 0)
        row = {'qid': 'q1', 'cond': 'C0'}
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            A.evaluate([row, row], self.windows, self.intervals, ['C0'])

    def test_malformed_schema_types_and_nonfinite_times(self):
        for value in ('null', '[]', '1', '""', '"AB"'):
            _, issues, _ = A.parse_answer('{"P1":{"class":' + value + '}}', ['P1'], 3)
            self.assertIn('missing_or_invalid_class', issues)
        _, issues, _ = A.parse_answer('{"P1":{"class":"A","start_s":0,"end_s":NaN}}', ['P1'], 3)
        self.assertIn('invalid_time', issues)

    def test_extra_text_duplicate_keys_and_union_iou(self):
        _, issues, _ = A.parse_answer('```json\n{"P1":{"class":"E","class":"E","start_s":null,"end_s":null}}\n```', ['P1'], 3)
        self.assertIn('extra_text', issues)
        self.assertIn('duplicate_key', issues)
        self.assertEqual(A.tiou((0, 3), [[0, 2], [1, 3]]), 1)
        self.assertEqual(A.class_metrics([{'gold': 'A', 'prediction': 'INVALID'}], 'A')['f1'], 0)

    def test_paired_metrics_and_equal_class_macro_weight(self):
        def row(cls, prediction):
            return dict(qid='q1',condition='C4',person=cls,duration_s=3,
                        gold=cls,prediction=prediction,correct=cls==prediction,tiou=0)
        before=[row(c,'E') for c in A.CLASSES]
        after=[row(c,'C' if c=='C' else 'E') for c in A.CLASSES]
        unit=[dict(qid='q1',condition='C4',duration_s=3,received=True,invalid=False,
                   invalid_intermediate=False,retried=False,correct=False)]
        result=A.compare_evaluations(before,unit,after,unit,['C4'])
        per_class={x['class_label']:x for x in result['per_class']}
        self.assertEqual(per_class['C']['latest_f1'],1)
        self.assertEqual(per_class['A']['change_f1'],'unchanged')
        macro=next(x for x in result['aggregates'] if x['metric']=='macro_f1')
        self.assertAlmostEqual(macro['baseline'],(1/3)/5)
        self.assertAlmostEqual(macro['latest'],(1+.4)/5)
        self.assertAlmostEqual(macro['delta'],sum(x['delta_f1'] for x in result['per_class'])/5)
        self.assertEqual(result['changes']['C4']['newly_correct'],1)

    def test_paired_scope_mismatch_rejected_and_false_alarm_direction(self):
        before,units,_=self.evaluate('{"P1":{"class":"A","start_s":0,"end_s":1},"P2":{"class":"E","start_s":null,"end_s":null}}')
        with self.assertRaisesRegex(ValueError,'identical'):
            A.compare_evaluations(before,units,before[:-1],units,['C0'])
        self.assertEqual(A.metric_change(.1,.2,False),(.1,'declined'))
        self.assertEqual(A.metric_change(None,.2),(None,'undefined'))


if __name__ == '__main__':
    unittest.main()
