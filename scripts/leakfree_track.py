"""Uniform tracks + zone context for the leak-free benchmark.

Method inputs only: RUN/detections.jsonl (our detector) and, for the zone map, the supplied
per-frame zone membership on TRACKER ('skel') frames only (gt-box frames are excluded because
their zones leak the annotated event). No gold, no gt boxes.

Per window:
  detections score >= DET_MIN -> Hungarian IoU association to live tracks (gap <= MAX_GAP frames)
  -> keep tracks with >= max(MIN_LEN frames, MIN_FRAC of the window); centre-distance fallback links
  -> fill gaps <= FILL frames by linear interpolation -> IDs P1..Pk by first appearance, then x.
Zones: per-session kNN (k=15) on the foot point (x-centre, bottom) of skel boxes -> zone; applied to
our boxes; C3 lines rebuilt with the kit's run-length format (leakfree_common.zone_line).
Writes RUN/tracks.json (windows with boxes, ids, zfr, c3, phase) and RUN/zone_map_receipt.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402
import heuristic_calibration as HC  # noqa: E402

FOOT_FROM_HEAD = True  # occluded legs: foot row from the box top via the session's people-as-rulers fit

DET_MIN, IOU_MIN, MAX_GAP, MIN_LEN, MIN_FRAC, FILL = 0.5, 0.3, 8, 5, 0.10, 3
DET_MIN = float(__import__('os').environ.get('LEAKFREE_DET_MIN', DET_MIN))  # v1 frozen at 0.5
CENTRE_MAX, SIZE_RATIO = 0.5, 1.5  # fallback link: centre distance <= 0.5 box heights, height ratio <= 1.5


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def link_cost(a, b):
    v = iou(a, b)
    if v >= IOU_MIN:
        return 1 - v
    ha, hb = a[3] - a[1], b[3] - b[1]
    d = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) / max(ha, hb)
    if d <= CENTRE_MAX and max(ha, hb) / max(1, min(ha, hb)) <= SIZE_RATIO:
        return 0.75 + 0.2 * d / CENTRE_MAX  # always worse than any IoU link
    return 1.0


def track_window(frames, dets):
    tracks = []  # dict(boxes={f: box}, last=f)
    for f in frames:
        ds = [d[:4] for d in dets.get(f, []) if d[4] >= DET_MIN]
        live = [t for t in tracks if f - t['last'] <= MAX_GAP]
        used = set()
        if live and ds:
            cost = np.array([[link_cost(t['boxes'][t['last']], d) for d in ds] for t in live])
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < 1:
                    live[i]['boxes'][f] = ds[j]
                    live[i]['last'] = f
                    used.add(j)
        for j, d in enumerate(ds):
            if j not in used:
                tracks.append(dict(boxes={f: d}, last=f))
    keep = [t for t in tracks if len(t['boxes']) >= max(MIN_LEN, MIN_FRAC * len(frames))]
    for t in keep:
        fs = sorted(t['boxes'])
        for a, b in zip(fs, fs[1:]):
            if 1 < b - a <= FILL + 1:
                for g in range(a + 1, b):
                    w = (g - a) / (b - a)
                    t['boxes'][g] = [round(x + w * (y - x), 1) for x, y in zip(t['boxes'][a], t['boxes'][b])]
    keep.sort(key=lambda t: (min(t['boxes']), np.mean([b[0] + b[2] for b in t['boxes'].values()])))
    return {f'P{i + 1}': t['boxes'] for i, t in enumerate(keep)}


def zone_maps(w):
    maps, receipt = {}, {}
    for s in sorted({x['session'] for x in w.values()}):
        X, y = [], []
        for x in w.values():
            if x['session'] != s:
                continue
            b = x['boxes']
            b = b[b.src == 'skel']
            for r in b.itertuples():
                z = x['zfr'].get(r.P, {}).get(r.frame_index)
                if z is not None:
                    X.append(((r.x1 + r.x2) / 2, r.y2))
                    y.append(z)
        X, y = np.array(X), np.array(y)
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(y))
        cut = len(y) // 5
        m = KNeighborsClassifier(15).fit(X[idx[cut:]], y[idx[cut:]])
        receipt[s] = dict(points=len(y), heldout_accuracy=round(float((m.predict(X[idx[:cut]]) == y[idx[:cut]]).mean()), 4))
        maps[s] = KNeighborsClassifier(15).fit(X, y)
    return maps, receipt


def main():
    w = C.windows(set(C.DEV + C.CONF))
    dets = {}
    for r in C.readrows(C.RUN / 'detections.jsonl'):
        dets.setdefault(r['session'], {})[r['frame']] = r['boxes']
    maps, receipt = zone_maps(w)
    cal = HC.fit_sessions({x['session'] for x in w.values()}, w)

    def foot(b, s):
        a, y0 = cal[s]['a'], cal[s]['y0']
        est = (b[1] - a * y0) / (1 - a) if FOOT_FROM_HEAD else b[3]
        return min(C.SRC_H - 1, max(b[3], est))
    out, missing = [], 0
    for q in sorted(w, key=lambda q: (w[q]['session'], w[q]['s0'])):
        x = w[q]
        frames = list(range(x['s0'], x['s0'] + x['N']))
        if any(f not in dets.get(x['session'], {}) for f in frames):
            missing += 1
            continue
        tr = track_window(frames, dets[x['session']])
        zfr, boxes = {}, []
        for pid, bs in tr.items():
            fs = sorted(bs)
            pts = np.array([((bs[f][0] + bs[f][2]) / 2, foot(bs[f], x['session'])) for f in fs])
            zs = maps[x['session']].predict(pts) if len(fs) else []
            zfr[pid] = {f: str(z) for f, z in zip(fs, zs)}
            boxes += [dict(P=pid, frame_index=f, x1=b[0], y1=b[1], x2=b[2], y2=b[3]) for f, b in sorted(bs.items())]
        out.append(dict(qid=q, session=x['session'], cohort='development' if x['session'] in C.DEV else 'confirmation',
                        W=x['W'], N=x['N'], s0=x['s0'], phase=x['phase'], ids=list(tr), boxes=boxes,
                        zfr={p: {str(f): z for f, z in v.items()} for p, v in zfr.items()},
                        c3={p: C.zone_line(p, zfr[p], x['s0']) for p in tr}))
    text = json.dumps(dict(detector='PekingU/rtdetr_r50vd', params=dict(DET_MIN=DET_MIN, IOU_MIN=IOU_MIN, MAX_GAP=MAX_GAP, MIN_LEN=MIN_LEN,
                                                                         MIN_FRAC=MIN_FRAC, FILL=FILL, CENTRE_MAX=CENTRE_MAX, SIZE_RATIO=SIZE_RATIO), windows=out))
    for forbidden in ('"gold', '"src', 'intervals'):
        assert forbidden not in text, forbidden
    C.TRACKS.write_text(text + '\n')
    (C.RUN / C.TRACKS.name.replace('tracks', 'zone_map_receipt')).write_text(json.dumps(dict(knn=receipt, calibration=cal, foot_from_head=FOOT_FROM_HEAD), indent=1) + '\n')
    print('windows', len(out), 'skipped (frames not ready)', missing, 'people', sum(len(o['ids']) for o in out))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
