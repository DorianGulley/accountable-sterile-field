"""Derive candidate physical facts (X1 orientation, X2 passing) without labels.

X1  zone.back / pair.front from 2D ViTPose keypoints (RUN/pose/keypoints.jsonl)
X2  pair.passing from supplied tracked boxes over all 15 frames (RUN/tracks.json)

Facts are emitted for exactly the baseline fact keys (qid, person, target, n) so
the diagnostic can substitute one predicate family at a time. Thresholds below
were fixed before any candidate outcome was scored (protocol.json).
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gold_guided_diagnostics as D  # noqa: E402  (baseline fact keys only; no gold read here)

KP_MIN = 0.3          # keypoint confidence floor
SHOULDER_RATIO = 0.75  # expected shoulder width / torso length
BACK_T, BACK_F = -0.5, 0.0
FRONT_T, FRONT_F = 0.5, 0.0
PASS_T, PASS_F, PASS_GAP = 0.25, 0.10, 0.15


NEAR_T, NEAR_F, TABLE_HEIGHT, DEPTH_SCALE = 0.18, 0.36, 0.53, 2.0


def table_plane_gap(person, surface):
    """Gap between the person's tabletop-height cross-section and a surface box, in person heights."""
    h = max(1.0, person[3] - person[1])
    x, y = (person[0] + person[2]) / 2, person[3] - TABLE_HEIGHT * h
    half = min((person[2] - person[0]) / 2, 0.15 * h)
    gx = max(0.0, surface[0] - x, x - surface[2]) - half
    gy = max(0.0, surface[1] - y, y - surface[3])
    return math.hypot(max(0.0, gx), DEPTH_SCALE * gy) / h


def facing(row):
    """Unit facing vector in an image ground-plane proxy: +x image right, +y toward camera; None if unknown."""
    if row is None:
        return None
    k, s = row['keypoints'], row['scores']
    if s[5] < KP_MIN or s[6] < KP_MIN:
        return None
    ls, rs = k[5], k[6]
    mid = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
    b = row['box']
    if s[11] >= KP_MIN and s[12] >= KP_MIN:
        torso = math.dist(mid, ((k[11][0] + k[12][0]) / 2, (k[11][1] + k[12][1]) / 2))
    else:
        torso = 0.3 * (b[3] - b[1])
    width = max(1.0, SHOULDER_RATIO * torso)
    fy = max(-1.0, min(1.0, -(rs[0] - ls[0]) / width))
    side = math.sqrt(max(0.0, 1 - fy * fy))
    head = [(k[i][0], s[i]) for i in range(5) if s[i] >= KP_MIN]
    sign = 0
    if head:
        hx = sum(x * w for x, w in head) / sum(w for _, w in head)
        if abs(hx - mid[0]) > 0.1 * width:
            sign = 1 if hx > mid[0] else -1
    if sign == 0:
        if abs(fy) < 0.5:
            return None  # profile view with unknown left/right facing
        side = 0.0
    v = (sign * side, fy)
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n)


def waist(row):
    k, s, b = row['keypoints'], row['scores'], row['box']
    if s[11] >= KP_MIN and s[12] >= KP_MIN:
        return ((k[11][0] + k[12][0]) / 2, (k[11][1] + k[12][1]) / 2)
    return ((b[0] + b[2]) / 2, b[1] + 0.55 * (b[3] - b[1]))


def unit(v):
    n = math.hypot(*v)
    return None if n < 1e-6 else (v[0] / n, v[1] / n)


def toward_box(p, box):
    q = (min(max(p[0], box[0]), box[2]), min(max(p[1], box[1]), box[3]))
    d = unit((q[0] - p[0], q[1] - p[1]))
    return d or unit(((box[0] + box[2]) / 2 - p[0], (box[1] + box[3]) / 2 - p[1]))


def ground(b):
    return ((b[0] + b[2]) / 2, b[3])


def tri(x, t, f, greater=True):
    if x is None:
        return 'U'
    if greater:
        return 'T' if x >= t else 'F' if x <= f else 'U'
    return 'T' if x <= t else 'F' if x >= f else 'U'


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


def main(run):
    kp = load_keypoints(run, 'pose/keypoints.jsonl,pose_ext/keypoints.jsonl')
    tracks = load_tracks(run)
    nodes = json.loads((D.PHYSICAL / 'workspace_nodes.json').read_text())
    boxes = {(q, n['id']): n['box'] for q, v in nodes.items() for n in v}
    qids = [q for q in D.DEV_QIDS + D.EXT_QIDS if q in tracks]
    facts = D.baseline_facts(qids=qids)
    out = []
    for f in facts:
        e = dict(kind=f['kind'], qid=f['qid'], person=f['person'], target=f['target'], n=f['n'])
        me = kp.get((f['qid'], f['person'], f['n']))
        fv = facing(me)
        if f['kind'] == 'zone':
            d = toward_box(waist(me), boxes[f['qid'], f['target']]) if me else None
            dot = None if fv is None or d is None else fv[0] * d[0] + fv[1] * d[1]
            e['back'] = tri(dot, BACK_T, BACK_F, greater=False)
            e['back_dot'] = None if dot is None else round(dot, 3)
            # X3: table-plane proximity from the tracked box at frame n (protocol amendment 1).
            pb = next((x['box'] for x in next(p for p in tracks[f['qid']]['people'] if p['id'] == f['person'])['boxes']
                       if x['n'] == f['n']), None)
            if pb is None:
                e['near'] = 'U'
            else:
                e['table_plane_gap'] = gap = round(table_plane_gap(pb, boxes[f['qid'], f['target']]), 4)
                e['near'] = 'T' if gap <= NEAR_T else 'F' if gap >= NEAR_F else 'U'
        else:
            other = kp.get((f['qid'], f['target'], f['n']))
            fo = facing(other)
            d = unit((ground(other['box'])[0] - ground(me['box'])[0], ground(other['box'])[1] - ground(me['box'])[1])) if me and other else None
            if fv is None or fo is None or d is None:
                e['front'] = 'U'
            else:
                a, b = fv[0] * d[0] + fv[1] * d[1], fo[0] * d[0] + fo[1] * d[1]
                e['front'] = 'T' if a >= FRONT_T and b >= FRONT_T else 'F' if a <= FRONT_F or b <= FRONT_F else 'U'
                e['front_dots'] = [round(a, 3), round(b, 3)]
            # X2: window-level relative passing from supplied tracks (all frames).
            c = tracks[f['qid']]
            pa = {x['n']: x['box'] for x in next(p for p in c['people'] if p['id'] == f['person'])['boxes']}
            pb = {x['n']: x['box'] for x in next(p for p in c['people'] if p['id'] == f['target'])['boxes']}
            common = sorted(set(pa) & set(pb))
            if len(common) >= 3:
                h = sum(min(pa[n][3] - pa[n][1], pb[n][3] - pb[n][1]) for n in common) / len(common)
                rel = [((ground(pa[n])[0] - ground(pb[n])[0]) / h, (ground(pa[n])[1] - ground(pb[n])[1]) / h) for n in common]
                disp = max(math.dist(u, v) for u in rel for v in rel)
                gap = min(D.BASE.box_gap(pa[n], pb[n]) / max(1, min(pa[n][3] - pa[n][1], pb[n][3] - pb[n][1])) for n in common)
                e['passing'] = 'T' if disp >= PASS_T and gap <= PASS_GAP else 'F' if disp <= PASS_F else 'U'
                e['relative_displacement'] = round(disp, 3)
                e['min_gap_ratio'] = round(gap, 3)
            else:
                e['passing'] = 'U'
        out.append(e)
    path = run / 'pose/facts.jsonl'
    path.write_text(''.join(json.dumps(x) + '\n' for x in out))
    receipt = dict(facts=len(out), facts_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   keypoints_sha256=hashlib.sha256((run / 'pose/keypoints.jsonl').read_bytes()).hexdigest(),
                   tracks_sha256=hashlib.sha256((run / 'tracks.json').read_bytes()).hexdigest(),
                   derivation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   parameters=dict(KP_MIN=KP_MIN, SHOULDER_RATIO=SHOULDER_RATIO, BACK=[BACK_T, BACK_F], FRONT=[FRONT_T, FRONT_F],
                                   PASS=[PASS_T, PASS_F, PASS_GAP], NEAR=[NEAR_T, NEAR_F], TABLE_HEIGHT=TABLE_HEIGHT, DEPTH_SCALE=DEPTH_SCALE),
                   missing_keypoints=sum((f['qid'], f['person'], f['n']) not in kp for f in facts))
    (run / 'pose/facts_receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps(receipt, indent=1))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    main(a.parse_args().run.resolve())
