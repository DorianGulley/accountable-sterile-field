"""Amendment-2 candidate facts: heuristic metric proximity/passing and smoothed orientation.

No labels are read. Emits facts for the baseline fact keys so the diagnostic can
substitute predicate families one at a time. Usage:
  metric_facts.py RUN [--f F] [--person-m H] [--keypoints pose/keypoints.jsonl] [--out pose/metric_facts.jsonl]
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gold_guided_diagnostics as D  # noqa: E402
import heuristic_calibration as HC  # noqa: E402
import pose_facts as PF  # noqa: E402

BODY_R, NEAR_T, NEAR_F = 0.20, 0.30, 0.60
PASS_T, PASS_F, PASS_GAP = 0.50, 0.20, 0.30
SMOOTH, MIN_KNOWN = 2, 3


def smoothed(series, n):
    vs = [series.get(m) for m in range(n - SMOOTH, n + SMOOTH + 1)]
    vs = [v for v in vs if v is not None]
    if len(vs) < MIN_KNOWN:
        return None
    s = (sum(v[0] for v in vs), sum(v[1] for v in vs))
    return PF.unit(s)


def floor_dir(f):
    """Image facing (x right, y toward camera) -> floor axes (X right, Z away from camera)."""
    return None if f is None else (f[0], -f[1])


def tri(x, t, f):
    return 'U' if x is None else 'T' if x <= t else 'F' if x >= f else 'U'


def load_tracks(run):
    clips = {}
    for name in ('tracks.json', 'tracks_ext.json'):
        if (run / name).exists():
            clips.update({c['qid']: c for c in json.loads((run / name).read_text())['clips']})
    return clips


def load_keypoints(run, paths):
    out = {}
    for p in paths.split(','):
        if (run / p).exists():
            out.update({(r['qid'], r['person'], r['n']): r for r in D.readrows(run / p)})
    return out


def main(run, f_override, person_m, kp_path, out_path):
    tracks = load_tracks(run)
    fit = json.loads((run / 'calibration_fit.json').read_text())['sessions']
    kp = load_keypoints(run, kp_path)
    nodes = json.loads((D.PHYSICAL / 'workspace_nodes.json').read_text())
    boxes = {(q, n['id']): n['box'] for q, v in nodes.items() for n in v}
    cams = {s: HC.Camera(v['a'], v['y0'], f_override or v['f_vp'], person_m) for s, v in fit.items()}
    raw = {k: PF.facing(r) for k, r in kp.items()}
    track_box = {(q, p['id'], b['n']): b['box'] for q, c in tracks.items() for p in c['people'] for b in p['boxes']}

    def floor(q, pid, n):
        b = track_box.get((q, pid, n))
        if b is None or b[3] >= HC.H - 40:
            return None
        return cams[tracks[q]['session']].to_plane((b[0] + b[2]) / 2, b[3], 0.0)

    def face(q, pid, n):
        return smoothed({m: raw.get((q, pid, m)) for m in range(n - SMOOTH, n + SMOOTH + 1)}, n)

    qids = [q for q in D.DEV_QIDS + D.EXT_QIDS if q in tracks]
    out = []
    for f in D.baseline_facts(qids=qids):
        q, p, n = f['qid'], f['person'], f['n']
        cam = cams[tracks[q]['session']]
        e = dict(kind=f['kind'], qid=q, person=p, target=f['target'], n=n)
        me = floor(q, p, n)
        if f['kind'] == 'zone':
            poly = HC.box_on_plane(cam, boxes[q, f['target']], HC.TABLE_M)
            gap = None if me is None or poly is None else max(0.0, HC.point_polygon_distance(me, poly) - BODY_R)
            e['near'] = tri(gap, NEAR_T, NEAR_F)
            e['gap_m'] = None if gap is None else round(gap, 3)
            # M3: smoothed facing vs image direction to table (same geometry as X1).
            r = kp.get((q, p, n))
            fv = face(q, p, n)
            d = PF.toward_box(PF.waist(r), boxes[q, f['target']]) if r else None
            dot = None if fv is None or d is None else fv[0] * d[0] + fv[1] * d[1]
            e['back'] = PF.tri(dot, PF.BACK_T, PF.BACK_F, greater=False)
        else:
            o = f['target']
            them = floor(q, o, n)
            gap = None if me is None or them is None else max(0.0, math.dist(me, them) - 2 * BODY_R)
            e['near'] = tri(gap, NEAR_T, NEAR_F)
            d = None if me is None or them is None else PF.unit((them[0] - me[0], them[1] - me[1]))
            # pair.front raw (M2) and smoothed (M3) in floor axes
            for key, fn in [('front', lambda pid: floor_dir(raw.get((q, pid, n)))), ('front_smoothed', lambda pid: floor_dir(face(q, pid, n)))]:
                a, b = fn(p), fn(o)
                if a is None or b is None or d is None:
                    e[key] = 'U'
                else:
                    x, y = a[0] * d[0] + a[1] * d[1], b[0] * d[0] + b[1] * d[1]
                    e[key] = 'T' if x >= .5 and y >= .5 else 'F' if x <= 0 or y <= 0 else 'U'
            rel, gaps = [], []
            for m in range(15):
                u, v = floor(q, p, m), floor(q, o, m)
                if u and v:
                    rel.append((u[0] - v[0], u[1] - v[1]))
                    gaps.append(max(0.0, math.dist(u, v) - 2 * BODY_R))
            if len(rel) >= 3:
                disp = max(math.dist(a, b) for a in rel for b in rel)
                e['passing'] = 'T' if disp >= PASS_T and min(gaps) <= PASS_GAP else 'F' if disp <= PASS_F else 'U'
                e['rel_disp_m'] = round(disp, 3)
            else:
                e['passing'] = 'U'
        out.append(e)
    path = run / out_path
    path.write_text(''.join(json.dumps(x) + '\n' for x in out))
    print(json.dumps(dict(out=str(out_path), facts=len(out), f=f_override or 'f_vp', person_m=person_m, keypoints=kp_path,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          derivation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    a.add_argument('--f', type=float, default=None)
    a.add_argument('--person-m', type=float, default=HC.PERSON_M)
    a.add_argument('--keypoints', default='pose/keypoints.jsonl,pose_ext/keypoints.jsonl')
    a.add_argument('--out', default='pose/metric_facts.jsonl')
    x = a.parse_args()
    main(x.run.resolve(), x.f, x.person_m, x.keypoints, x.out)
