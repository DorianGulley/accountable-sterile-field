import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import leakfree_run_lp as R  # noqa: E402


def res(tokens):
    """tokens: list of (token, {alt: prob}) -> a vLLM-style chat response."""
    content = ''.join(t for t, _ in tokens)
    lp = [dict(token=t, logprob=0.0, top_logprobs=[dict(token=a, logprob=math.log(p)) for a, p in alts.items()]) for t, alts in tokens]
    return dict(choices=[dict(message=dict(content=content), logprobs=dict(content=lp), finish_reason='stop')], usage={})


class TestLogprobs(unittest.TestCase):
    def test_class_probs_letter_token(self):
        r = res([('{"P1": {"class": "', {}), ('E', {'E': 0.7, 'A': 0.2, 'B': 0.05}), ('", "start_s": null}, "P2": {"class": "', {}),
                 ('A', {'A': 0.6, 'E': 0.4}), ('"}}', {})])
        cp = R.class_probs(r)
        self.assertAlmostEqual(cp['P1']['p']['E'], 0.7 / 0.95)
        self.assertAlmostEqual(cp['P1']['p']['A'], 0.2 / 0.95)
        self.assertEqual(cp['P1']['p']['D'], 0.0)
        self.assertAlmostEqual(cp['P2']['p']['A'], 0.6)
        self.assertAlmostEqual(cp['P1']['mass'], 0.95)

    def test_class_probs_merged_prefix_token(self):
        # the letter is inside a token that also carries the opening quote
        r = res([('{"P1": {"class":', {}), (' "E', {' "E': 0.5, ' "C': 0.3, ' null': 0.2}), ('"}}', {})])
        cp = R.class_probs(r)
        self.assertAlmostEqual(cp['P1']['p']['E'], 0.5 / 0.8)
        self.assertAlmostEqual(cp['P1']['p']['C'], 0.3 / 0.8)

    def test_probe_probs(self):
        r = res([('{"A": "', {}), ('no', {'no': 0.9, 'yes': 0.1}), ('", "B": "', {}), ('yes', {'yes': 0.55, 'no': 0.45}),
                 ('", "C": "', {}), ('no', {'no': 1.0}), ('", "D": "', {}), ('no', {'no': 0.8, 'Yes': 0.2}), ('"}', {})])
        pp = R.probe_probs(r)
        self.assertAlmostEqual(pp['A']['p_yes'], 0.1)
        self.assertAlmostEqual(pp['B']['p_yes'], 0.55)
        self.assertEqual(pp['C']['p_yes'], 0.0)
        self.assertAlmostEqual(pp['D']['p_yes'], 0.2)
        self.assertEqual(pp['B']['ans'], 'yes')
        self.assertTrue(R.probe_valid(r['choices'][0]['message']['content']))

    def test_trailing_stop_token_allowed(self):
        r = res([('{"P1": {"class": "', {}), ('C', {'C': 0.9, 'E': 0.1}), ('"}}', {}), ('<|im_end|>', {})])
        r['choices'][0]['message']['content'] = '{"P1": {"class": "C"}}'
        self.assertAlmostEqual(R.class_probs(r)['P1']['p']['C'], 0.9)

    def test_mismatched_tokens_give_none(self):
        r = res([('{"P1": {"class": "E"}}', {})])
        r['choices'][0]['message']['content'] += ' '
        self.assertIsNone(R.class_probs(r))

    def test_kit_functions_verbatim(self):
        kit = (Path(__file__).resolve().parents[1] / 'notebooks/qwen_benchmark_runs/multiclass-physical-subset-006/kit/vm/run_units.py')
        if not kit.exists():
            self.skipTest('kit not present')
        src = kit.read_text()
        for needle in ["RESTATE = ('Your answer did not follow the required format.", "'Keep the earlier answer where this part does not change it;",
                       "if not isinstance(d, dict) or set(d) != set(ids): return None"]:
            self.assertIn(needle, src)
            self.assertIn(needle, Path(R.__file__).read_text())


if __name__ == '__main__':
    unittest.main()
