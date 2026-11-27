"""Step 3: does a small trained classifier find breach signal in leak-free inputs? (development only)

Features per our track (method inputs only: tracks.json + zero-shot C4 output on our tracks):
  zone time fractions, sterile fraction, sterile<->unsterile switches, longest unsterile run next to a
  sterile stretch, foot speed (in body heights/s), box height, closest neighbour distance (in body
  heights) and frames spent within 0.5 heights, relative speed when close (passing), track coverage,
  window length, and the zero-shot C4 class for that track.
Labels (training only): gold class of the gold person the track is associated with (scorer's rule);
unassociated tracks are E. Leave-one-session-out over the 5 development sessions. The decision rule
(breach if max A-D probability >= t, class = argmax) picks t by inner leave-one-session-out on the
training sessions only, maximising A-D macro F1 at the person level of the training folds.
Confirmation is never loaded for training, tuning, or scoring here.

Usage: leakfree_learned.py [--model logreg|gbm]
Writes RUN/learned/{model}_dev_predictions.jsonl and RUN/learned/{model}_dev_report.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402
import leakfree_score as S  # noqa: E402

STERILE = {'scrub', 'patient', 'mayo_stand', 'back_table'}  # kit zone lines: outside/anesthesia are unsterile
CLASSES = 'ABCDE'
TS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def track_features(t, c4, zones_all):
    ids = t['ids']
    boxes = collections.defaultdict(dict)
    for b in t['boxes']:
        boxes[b['P']][int(b['frame_index'])] = (b['x1'], b['y1'], b['x2'], b['y2'])
    zfr = {p: {int(f): z for f, z in v.items()} for p, v in t['zfr'].items()}
    N, W = int(t['N']), float(t['W'])
    feats = {}
    for p in ids:
        fb = boxes[p]
        fr = sorted(fb)
        if not fr:
            continue
        z = [zfr.get(p, {}).get(f) for f in fr]
        zf = {f'zone_{k}': sum(v == k for v in z) / len(z) for k in zones_all}
        st = [v in STERILE if v else None for v in z]
        switches = sum(1 for a, b in zip(st, st[1:]) if a is not None and b is not None and a != b)
        h = np.array([fb[f][3] - fb[f][1] for f in fr])
        foot = np.array([((fb[f][0] + fb[f][2]) / 2, fb[f][3]) for f in fr])
        sp = np.linalg.norm(np.diff(foot, axis=0), axis=1) / h[1:] * 5 if len(fr) > 1 else np.zeros(1)
        near, rel = [], []
        for f in fr:
            ds = []
            for q in ids:
                if q != p and f in boxes[q]:
                    o = boxes[q][f]
                    d = np.hypot((fb[f][0] + fb[f][2] - o[0] - o[2]) / 2, fb[f][3] - o[3]) / max(1, fb[f][3] - fb[f][1])
                    ds.append((d, q))
            if ds:
                d, q = min(ds)
                near.append(d)
                if d < 0.5 and f + 1 in fb and f + 1 in boxes[q]:
                    a, o = fb, boxes[q]
                    rel.append(abs(((a[f + 1][0] + a[f + 1][2]) - (a[f][0] + a[f][2])) - ((o[f + 1][0] + o[f + 1][2]) - (o[f][0] + o[f][2]))) / 2 / max(1, h.mean()) * 5)
        cls = c4.get(p, {}).get('class', 'E') if isinstance(c4.get(p), dict) else 'E'
        f = dict(zf, sterile_frac=float(np.mean([s for s in st if s is not None])) if any(s is not None for s in st) else 0.5,
                 switches=switches, coverage=len(fr) / N, W=W, speed_mean=float(sp.mean()), speed_max=float(sp.max()),
                 height=float(h.mean()) / 2160, near_min=min(near) if near else 5.0,
                 near_frac=float(np.mean([d < 0.5 for d in near])) if near else 0.0,
                 rel_speed_close=max(rel) if rel else 0.0)
        for k in 'ABCD':
            f[f'c4_{k}'] = float(cls == k)
        feats[p] = f
    return feats


def build():
    tracks, w, intervals = S.load()
    dev = {q: t for q, t in tracks.items() if t['cohort'] == 'development'}
    c4 = {}
    for r in C.readrows(C.RUN / 'out_qwen_bf16.jsonl'):
        try:
            c4[r['qid']] = json.loads(r['text'])
        except (json.JSONDecodeError, TypeError):
            c4[r['qid']] = {}
    zones_all = sorted({z for t in dev.values() for v in t['zfr'].values() for z in v.values()})
    rows = []
    for q, t in dev.items():
        m, _ = S.associate(t, w[q])
        lab = {k: w[q]['gold'][g] for g, ks in m.items() for k in ks}
        for p, f in track_features(t, c4.get(q, {}), zones_all).items():
            rows.append(dict(qid=q, session=t['session'], W=t['W'], person=p, y=lab.get(p, 'E'), f=f))
    names = sorted(rows[0]['f'])
    X = np.array([[r['f'][n] for n in names] for r in rows])
    y = np.array([CLASSES.index(r['y']) for r in rows])
    s = np.array([r['session'] for r in rows])
    return rows, names, X, y, s, tracks, w, intervals


def model(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == 'gbm':
        return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, class_weight='balanced', random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.3, class_weight='balanced'))


def proba_full(m, X):
    p = np.zeros((len(X), 5))
    p[:, m.classes_] = m.predict_proba(X)
    return p


def decide(P, t):
    breach = P[:, :4].max(1) >= t
    return np.where(breach, P[:, :4].argmax(1), 4)


def macro_tracks(pred, y):
    f = []
    for c in range(4):
        tp = ((pred == c) & (y == c)).sum()
        d = (pred == c).sum() + (y == c).sum()
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


def loso(kind, X, y, s):
    P = np.zeros((len(y), 5))
    chosen = {}
    for sess in sorted(set(s)):
        tr, te = s != sess, s == sess
        inner = np.zeros((tr.sum(), 5))
        str_ = s[tr]
        for s2 in sorted(set(str_)):
            a, b = str_ != s2, str_ == s2
            inner[b] = proba_full(model(kind).fit(X[tr][a], y[tr][a]), X[tr][b])
        t = max(TS, key=lambda t: (macro_tracks(decide(inner, t), y[tr]), t))
        chosen[sess] = t
        P[te] = proba_full(model(kind).fit(X[tr], y[tr]), X[te])
        P[te, 4] = np.where(P[te, :4].max(1) >= t, P[te, 4], 1.0)  # encode the decision
    return P, chosen


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--model', default='logreg', choices=['logreg', 'gbm'])
    a.add_argument('--drop', default='', help='comma-separated feature prefixes to remove (ablation)')
    x = a.parse_args()
    rows, names, X, y, s, tracks, w, intervals = build()
    if x.drop:
        keep = [i for i, n in enumerate(names) if not any(n.startswith(d) for d in x.drop.split(','))]
        names, X = [names[i] for i in keep], X[:, keep]
    tag = x.model + (f'_no_{x.drop.replace(",", "_")}' if x.drop else '')
    if C.TRACKS.name != 'tracks.json':
        tag += '_' + C.TRACKS.stem
    P, chosen = loso(x.model, X, y, s)
    pred = np.array([CLASSES.index('E') if P[i, 4] == 1.0 else int(P[i, :4].argmax()) for i in range(len(y))])
    by_q = collections.defaultdict(dict)
    for r, k in zip(rows, pred):
        by_q[r['qid']][r['person']] = dict(**{'class': CLASSES[k]}, start_s=0.0, end_s=float(r['W']))
    out = C.RUN / 'learned'
    out.mkdir(exist_ok=True)
    pp = out / f'{tag}_dev_predictions.jsonl'
    pp.write_text(''.join(json.dumps(dict(qid=q, cond='C4', W=int(tracks[q]['W']), text=json.dumps(v))) + '\n' for q, v in by_q.items()))
    dev_q = {q for q, t in tracks.items() if t['cohort'] == 'development'}
    preds = {q: by_q.get(q, {}) for q in dev_q}
    recs, extra = S.gold_records(preds, {q: tracks[q] for q in dev_q}, w)
    rep = S.metrics(recs, w, intervals, dev_q)
    rep['thresholds_by_held_out_session'] = chosen
    rep['track_label_counts'] = dict(collections.Counter(CLASSES[v] for v in y))
    rep['unmatched_track_breach_predictions'] = extra
    m = model(x.model).fit(X, y)
    if x.model == 'logreg':
        coef = m[-1].coef_
        rep['top_features'] = {CLASSES[c]: sorted(zip(names, coef[i].round(2).tolist()), key=lambda z: -abs(z[1]))[:6]
                               for i, c in enumerate(m[-1].classes_)}
    (out / f'{tag}_dev_report.json').write_text(json.dumps(rep, indent=1) + '\n')
    s_ = rep['summary']
    print(tag, 'thresholds', chosen, 'labels', rep['track_label_counts'])
    print('dev acc %.1f  violation F1 %.1f  FA %.1f  ' % (100 * s_['accuracy'], 100 * s_['violation_f1'], 100 * s_['false_alarm_rate']) +
          '  '.join('%s %.1f' % (c, 100 * (rep['classes'][c]['f1'] or 0)) for c in 'ABCD') + '  macro A-D %.1f' % (100 * s_['macro_f1_ABCD']))


if __name__ == '__main__':
    main()
