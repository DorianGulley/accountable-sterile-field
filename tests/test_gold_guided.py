import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

try:
    import gold_guided_diagnostics as D
    import pose_facts as PF
except Exception as exc:  # frozen run-local rules live in ignored notebooks/
    D = None
    REASON = str(exc)


def zone(**kw):
    f = dict(kind='zone', qid='q', person='P1', target='W1', n=0, t=0.0, sterile='T', near='T', back='F',
             contact='F', handling='F', object_belongs='F', clothing='covering_gown', outside='F', id='z')
    f.update(kw)
    return f


@unittest.skipIf(D is None, 'run-006 frozen sources unavailable')
class GoldGuidedTests(unittest.TestCase):
    def test_interpreter_is_frozen_zone_rule(self):
        self.assertEqual(D.classes_of(zone(back='T')), ['A'])
        self.assertEqual(D.classes_of(zone(outside='T')), ['B'])
        self.assertEqual(D.classes_of(zone(outside='T', contact='U')), [])
        pair = dict(kind='pair', near='T', front='T', passing='U')
        self.assertEqual(D.classes_of(pair), [])
        self.assertEqual(D.classes_of(dict(pair, passing='T')), ['D'])

    def test_substitution_never_falls_back_to_baseline(self):
        base = [zone(back='T')]
        out = D.substitute(base, [], {'zone': ['back']})
        self.assertEqual(out[0]['back'], 'U')
        out = D.substitute(base, [dict(kind='zone', qid='q', person='P1', target='W1', n=0, back='F')], {'zone': ['back']})
        self.assertEqual(out[0]['back'], 'F')
        self.assertEqual(out[0]['near'], 'T')

    def test_component_status(self):
        s = D.component_status(zone(back='U'), 'A')
        self.assertEqual(s, dict(sterile='S', near='S', back='U'))

    def test_facing_geometry(self):
        kp = [[0, 0]] * 17
        sc = [0.0] * 17
        kp = [list(x) for x in kp]
        # Facing camera: left shoulder on image right; nose centred.
        kp[5], kp[6], kp[11], kp[12], kp[0] = [110, 100], [90, 100], [110, 140], [90, 140], [100, 90]
        for i in (0, 5, 6, 11, 12):
            sc[i] = 0.9
        f = PF.facing(dict(keypoints=kp, scores=sc, box=[80, 80, 120, 250]))
        self.assertGreater(f[1], 0.9)
        kp[5], kp[6] = [90, 100], [110, 100]
        self.assertLess(PF.facing(dict(keypoints=kp, scores=sc, box=[80, 80, 120, 250]))[1], -0.9)
        sc[5] = 0.1
        self.assertIsNone(PF.facing(dict(keypoints=kp, scores=sc, box=[80, 80, 120, 250])))


try:
    import heuristic_calibration as HC
except Exception:  # numpy missing in a minimal env
    HC = None


@unittest.skipIf(HC is None, 'numpy unavailable')
class CalibrationTests(unittest.TestCase):
    def test_horizon_and_monotone_depth(self):
        cam = HC.Camera(a=0.6, y0=300, f=2500)
        self.assertIsNone(cam.to_plane(HC.CX, 299, 0.0))  # above horizon
        near, far = cam.to_plane(HC.CX, 2000, 0.0), cam.to_plane(HC.CX, 1200, 0.0)
        self.assertLess(near[1], far[1])
        self.assertAlmostEqual(near[0], 0.0, places=6)
        # A person standing at the far point has the pinhole height predicted by a*(y-y0).
        self.assertAlmostEqual(cam.hc, 1.70 / 0.6)

    def test_point_polygon_distance(self):
        sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
        self.assertEqual(HC.point_polygon_distance((0.5, 0.5), sq), 0.0)
        self.assertAlmostEqual(HC.point_polygon_distance((2, 0.5), sq), 1.0)


if __name__ == '__main__':
    unittest.main()
