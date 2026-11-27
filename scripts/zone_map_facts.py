"""Amendment 3: zone-map proximity facts (target ZMAP) from supplied zone context. No labels.

Per session, a floor map of sterile/unsterile zones is built from the foot points
of every tracked person-frame in OTHER windows of that session (supplied zone
membership, mapped to metres with the heuristic calibration). For each person at
each sampled frame we emit one zone fact against the sterile-zone map.
"""
import argparse
import collections
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gold_guided_diagnostics as D  # noqa: E402
import heuristic_calibration as HC  # noqa: E402

STERILE = {'scrub', 'patient', 'back_table', 'mayo_stand'}
UNSTERILE = {'outside', 'anesthesia'}
K, ANCHOR_SHARE = 10, 0.6
NEAR_T, NEAR_F = 0.50, 0.80
SAMPLES = (0, 4, 7, 10, 14)


def main(run, out_name):
    windows = pickle.load(open(HC.PKL, 'rb'))
    fit = json.loads((run / 'calibration_fit.json').read_text())['sessions']
    cams = {s: HC.Camera(v['a'], v['y0'], v['f_vp']) for s, v in fit.items()}
    qids = [q for q in D.DEV_QIDS + D.EXT_QIDS if q in {m['qid'] for m in json.loads((D.PHYSICAL / 'focused_manifest.json').read_text())}]
    sessions = {windows[q]['session'] for q in qids}
    # floor samples per session, tagged with window id
    pts = collections.defaultdict(list)
    for q, x in windows.items():
        if x['session'] not in sessions:
            continue
        cam = cams[x['session']]
        b = x['boxes']
        for r in b.itertuples():
            z = x['zfr'].get(r.P, {}).get(r.frame_index)
            if z is None or r.y2 >= HC.H - 40:
                continue
            fp = cam.to_plane((r.x1 + r.x2) / 2, r.y2, 0.0)
            if fp:
                pts[x['session']].append((fp[0], fp[1], z in STERILE, q))
    # run-006 Qwen contact/handling per person-frame (any workspace target)
    contact = collections.defaultdict(list)
    for f in D.baseline_facts(qids=qids):
        if f['kind'] == 'zone':
            contact[f['qid'], f['person'], f['n']].append((f['contact'], f['handling']))

    def agg(vals):
        return 'T' if 'T' in vals else 'F' if vals and all(v == 'F' for v in vals) else 'U'

    out = []
    for q in qids:
        x = windows[q]
        S = x['session']
        arr = np.array([(a, b, s) for a, b, s, w in pts[S] if w != q], dtype=float)
        xy, st = arr[:, :2], arr[:, 2] > 0.5
        # sterile anchors: majority-sterile neighbourhoods (subsample for speed)
        idx = np.nonzero(st)[0]
        anchors = []
        for i in idx[::3]:
            d2 = ((xy - xy[i]) ** 2).sum(1)
            nn = np.argpartition(d2, K)[:K]
            if st[nn].mean() >= ANCHOR_SHARE:
                anchors.append(xy[i])
        anchors = np.array(anchors)
        cam = cams[S]
        b = x['boxes']
        for p in x['ids']:
            for n in SAMPLES:
                fi = x['s0'] + n
                row = b[(b.P == p) & (b.frame_index == fi)]
                zone = x['zfr'].get(p, {}).get(fi)
                if row.empty or zone is None:
                    continue
                r = row.iloc[0]
                fp = None if r.y2 >= HC.H - 40 else cam.to_plane((r.x1 + r.x2) / 2, r.y2, 0.0)
                d = None if fp is None or not len(anchors) else float(np.sqrt(((anchors - fp) ** 2).sum(1)).min())
                c = contact.get((q, p, n), [])
                out.append(dict(kind='zone', qid=q, person=p, target='ZMAP', n=n, t=n / 5, sterile='T',
                                outside='T' if zone in UNSTERILE else 'F' if zone in STERILE else 'U',
                                near='U' if d is None else 'T' if d <= NEAR_T else 'F' if d >= NEAR_F else 'U',
                                zone_gap_m=None if d is None else round(d, 3),
                                back='U', contact=agg([a for a, _ in c]), handling=agg([h for _, h in c]),
                                object_belongs='U', clothing='U', id=f'{q}|zmap|{p}|{n}', anchors=int(len(anchors))))
    path = run / out_name
    path.write_text(''.join(json.dumps(f) + '\n' for f in out))
    print(json.dumps(dict(facts=len(out), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          derivation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          near=dict(collections.Counter(f['near'] for f in out)),
                          outside_near=dict(collections.Counter(f['near'] for f in out if f['outside'] == 'T')))))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    a.add_argument('--out', default='pose/zmap_facts.jsonl')
    x = a.parse_args()
    main(x.run.resolve(), x.out)
