import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

try:
    import leakfree_common as C
    import leakfree_track as T
    import leakfree_score as S
except Exception as exc:  # numpy/scipy/sklearn or frozen kit copy missing
    C = None
    REASON = str(exc)


@unittest.skipIf(C is None, 'leak-free benchmark dependencies unavailable')
class LeakFreeTests(unittest.TestCase):
    def test_zone_line_matches_kit_format(self):
        self.assertEqual(C.zone_line('P1', {10: 'scrub', 11: 'scrub'}, 10), 'P1: in the scrub zone [sterile]')
        self.assertEqual(C.zone_line('P2', {10: 'outside', 11: 'back_table', 12: 'back_table'}, 10),
                         'P2: in the outside zone [unsterile] (0.0–0.2 s), then in the back table zone [sterile] (0.2–0.6 s)')

    def test_tracker_links_and_drops_short_tracks(self):
        frames = list(range(15))
        dets = {f: [[100 + 5 * f, 100, 200 + 5 * f, 400, .9]] for f in frames}
        dets[3].append([1000, 100, 1100, 400, .9])  # one-frame blip
        tr = T.track_window(frames, dets)
        self.assertEqual(list(tr), ['P1'])
        self.assertEqual(len(tr['P1']), 15)

    def test_tracker_bridges_short_gaps(self):
        frames = list(range(15))
        dets = {f: [[100, 100, 200, 400, .9]] for f in frames if f not in (6, 7)}
        tr = T.track_window(frames, dets)
        self.assertEqual(len(tr), 1)
        self.assertEqual(sorted(tr['P1']), frames)  # interpolated

    def test_amodal_overlap(self):
        amodal = [100, 100, 200, 500]
        self.assertGreater(S.overlap(amodal, [100, 100, 200, 300]), .9)  # visible upper body only
        self.assertEqual(S.overlap(amodal, [400, 100, 500, 300]), 0)
        # A forbidden key must never reach method inputs.
        self.assertNotIn('src', T.__doc__.split('Writes')[0].replace('skel', ''))

    def test_bootstrap_clusters_merge_overlapping_windows(self):
        import leakfree_bootstrap as B
        w = {'a': dict(session='S1', s0=0, N=15), 'b': dict(session='S1', s0=10, N=40),
             'c': dict(session='S1', s0=100, N=15), 'd': dict(session='S2', s0=0, N=15)}
        cl = B.clusters(w, list(w))
        self.assertEqual(cl['a'], cl['b'])
        self.assertNotEqual(cl['a'], cl['c'])
        self.assertNotEqual(cl['a'], cl['d'])

    def test_bootstrap_metrics_match_frozen_formula(self):
        import numpy as np
        import leakfree_bootstrap as B
        M = np.zeros((5, 5))
        M[0, 0], M[0, 4], M[4, 0], M[4, 4] = 2, 2, 2, 10  # A: tp 2, fn 2, fp 2
        m = B.metric_vec(M)
        self.assertAlmostEqual(float(m['A']), 0.5)
        self.assertAlmostEqual(float(m['macro_ABCD']), 0.125)
        self.assertAlmostEqual(float(m['false_alarm']), 2 / 12)


if __name__ == '__main__':
    unittest.main()
