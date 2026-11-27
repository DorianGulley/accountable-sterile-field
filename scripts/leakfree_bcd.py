"""B/C/D feature work on the v2 TRAINING sessions only (leave-one-session-out). Test sessions are never used or scored.

Extra per-track features, from method inputs only (our tracks, our zone map output, supplied phase):
  B/C  (unsterile person near / into the sterile field)
    ust_edge_*    : while in an unsterile zone, distance (body heights) from the foot line (centre and both bottom
                    corners) to the session's sterile floor region = foot points of all our tracks in that session
                    that our zone map put in a sterile zone (unsupervised, no labels)
    ust_person_*  : while unsterile, distance to the nearest person who is in a sterile zone in the same frame
    entered       : an unsterile frame followed later in the window by a sterile frame
    aspect_*      : box width/height (reaching), overall and while unsterile within 0.5 h of the sterile region
  D    (front-to-back while passing within ~1 ft; assumes people face where they walk)
    follow_frac   : close frames (neighbour < 1 h) where I walk toward the neighbour and they walk away from me
    led_frac      : the reverse (someone walks toward my back)
    approach_frac : close frames where I walk toward the neighbour
    cross         : the left/right order with a close neighbour flips (a pass)
    n_close_max   : most neighbours within 1 h at once
  phase_*         : supplied phase (same context the C4 prompt gets)
Usage: LEAKFREE_VERSION=v2 leakfree_bcd.py [--variants base,bc,d,phase,all]
"""
import argparse
import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402
import leakfree_learned as L  # noqa: E402
import leakfree_score as S  # noqa: E402
import leakfree_bootstrap as B  # noqa: E402

OUT = C.RUN / 'bcd'
INNER_FOLDS = 5


def foot_pts(b):
    x1, y1, x2, y2 = b
    return np.array([[(x1 + x2) / 2, y2], [x1, y2], [x2, y2]])


def sterile_clouds(tracks):
    pts = collections.defaultdict(list)
    for t in tracks.values():
        for b in t['boxes']:
            z = t['zfr'].get(b['P'], {}).get(str(b['frame_index']))
            if z in L.STERILE:
                pts[t['session']].append(((b['x1'] + b['x2']) / 2, b['y2']))
    return {s: cKDTree(np.unique(np.round(np.array(v)), axis=0)) for s, v in pts.items()}


def extra_features(t, tree, phases):
    boxes = collections.defaultdict(dict)
    for b in t['boxes']:
        boxes[b['P']][int(b['frame_index'])] = (b['x1'], b['y1'], b['x2'], b['y2'])
    zf = {p: {int(f): z for f, z in v.items()} for p, v in t['zfr'].items()}
    foot = {p: {f: np.array([(bb[0] + bb[2]) / 2, bb[3]]) for f, bb in fb.items()} for p, fb in boxes.items()}
    hgt = {p: {f: max(1.0, bb[3] - bb[1]) for f, bb in fb.items()} for p, fb in boxes.items()}

    def vel(p, f):
        a, b = foot[p].get(f - 1, foot[p].get(f)), foot[p].get(f + 1, foot[p].get(f))
        return (b - a) / max(1.0, hgt[p][f])  # body heights per frame (central difference)

    out = {}
    for p, fb in boxes.items():
        fr = sorted(fb)
        ust = [f for f in fr if zf.get(p, {}).get(f) and zf[p][f] not in L.STERILE]
        edge, pers, asp_near = [], [], []
        for f in ust:
            h = hgt[p][f]
            if tree is not None:
                d = tree.query(foot_pts(fb[f]))[0].min() / h
                edge.append(d)
                if d < 0.5:
                    asp_near.append((fb[f][2] - fb[f][0]) / h)
            ds = [np.linalg.norm(foot[p][f] - foot[q][f]) / h for q in boxes if q != p and f in boxes[q] and zf.get(q, {}).get(f) in L.STERILE]
            if ds:
                pers.append(min(ds))
        st = [zf.get(p, {}).get(f) in L.STERILE for f in fr if zf.get(p, {}).get(f)]
        entered = float(False in st and True in st[st.index(False):])
        follow = led = appr = close = 0
        cross, nmax, last_side = 0, 0, {}
        for f in fr:
            h = hgt[p][f]
            near = [(np.linalg.norm(foot[q][f] - foot[p][f]) / h, q) for q in boxes if q != p and f in boxes[q]]
            near = [(d, q) for d, q in near if d < 1.0]
            nmax = max(nmax, len(near))
            if not near:
                continue
            d, q = min(near)
            close += 1
            rel = foot[q][f] - foot[p][f]
            u = rel / max(1e-6, np.linalg.norm(rel))
            vp, vq = vel(p, f), vel(q, f)
            mv = lambda v: np.linalg.norm(v) > 0.01  # noqa: E731  (~0.05 body heights/s at 5 fps)
            toward = mv(vp) and vp @ u / np.linalg.norm(vp) > 0.5
            away = mv(vq) and vq @ u / np.linalg.norm(vq) > 0.5
            back_to_me = mv(vq) and vq @ -u / np.linalg.norm(vq) > 0.5
            mine_away = mv(vp) and vp @ -u / np.linalg.norm(vp) > 0.5
            appr += toward
            follow += toward and away
            led += back_to_me and mine_away
            side = np.sign(rel[0])
            if q in last_side and side and last_side[q] and side != last_side[q]:
                cross += 1
            last_side[q] = side
        f_ = dict(ust_edge_min=min(edge) if edge else 5.0, ust_edge_frac05=float(np.mean([e < 0.5 for e in edge])) if edge else 0.0,
                  ust_edge_frac025=float(np.mean([e < 0.25 for e in edge])) if edge else 0.0,
                  ust_person_min=min(pers) if pers else 5.0, ust_person_frac05=float(np.mean([e < 0.5 for e in pers])) if pers else 0.0,
                  entered=entered, aspect_max=max((bb[2] - bb[0]) / hgt[p][f] for f, bb in fb.items()),
                  aspect_ust_near=max(asp_near) if asp_near else 0.0,
                  follow_frac=follow / close if close else 0.0, led_frac=led / close if close else 0.0,
                  approach_frac=appr / close if close else 0.0, cross=cross, n_close_max=nmax)
        for ph in phases:
            f_[f'phase_{ph}'] = float(t['phase'] == ph)
        out[p] = f_
    return out


def build(cache):
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    rows, names, X, y, s, tracks, w, intervals = L.build()
    train = {q: t for q, t in tracks.items() if t['cohort'] == 'development'}
    trees = sterile_clouds(train)
    phases = sorted({t['phase'] for t in train.values()})
    ex = {q: extra_features(t, trees.get(t['session']), phases) for q, t in train.items()}
    enames = sorted(next(iter(next(iter(ex.values())).values())))
    E = np.array([[ex[r['qid']][r['person']][n] for n in enames] for r in rows])
    d = dict(rows=rows, names=names + enames, X=np.hstack([X, E]), y=y, s=s)
    cache.write_bytes(pickle.dumps(d))
    return d


def model(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier
    if kind == 'gbm_bin':
        return HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.05, min_samples_leaf=40,
                                              l2_regularization=1.0, class_weight='balanced', random_state=0)
    if kind == 'gbm_reg':  # shallower, larger leaves, L2: less room to memorise the two C-heavy sessions
        return HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.05, min_samples_leaf=60,
                                              l2_regularization=1.0, class_weight='balanced', random_state=0)
    return L.model(kind)


def fit_predict(kind, Xtr, ytr, Xte, wts=None):
    m = model(kind)
    m.fit(Xtr, ytr, sample_weight=wts) if wts is not None else m.fit(Xtr, ytr)
    return L.proba_full(m, Xte)


OVR_T = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01]  # 1.01 = never override


def fold(kind, X, y, s, sess, rule, X2=None):
    tr, te = s != sess, s == sess
    ss = sorted(set(s[tr]))
    groups = {g: i % INNER_FOLDS for i, g in enumerate(ss)}
    gi = np.array([groups[g] for g in s[tr]])
    inner = np.zeros((tr.sum(), 5))
    for k in range(INNER_FOLDS):
        inner[gi == k] = fit_predict(kind, X[tr][gi != k], y[tr][gi != k], X[tr][gi == k])
    Pte = fit_predict(kind, X[tr], y[tr], X[te])
    if rule in ('global', 'ovr'):
        t = max(L.TS, key=lambda t: (L.macro_tracks(L.decide(inner, t), y[tr]), t))
        pred_in, pred_te = L.decide(inner, t), L.decide(Pte, t)
        if rule == 'global':
            return te, pred_te, {'t': t}
        # one-vs-rest detectors for B, C, D: may only relabel people the main model calls E
        info = {'t': t}
        add_in, add_te = {}, {}
        for c in (1, 2, 3):
            yb = (y[tr] == c).astype(int)
            pin = np.zeros(tr.sum())
            for k in range(INNER_FOLDS):
                mb = model('gbm_bin').fit(X2[tr][gi != k], yb[gi != k])
                pin[gi == k] = mb.predict_proba(X2[tr][gi == k])[:, 1]
            pte = model('gbm_bin').fit(X2[tr], yb).predict_proba(X2[te])[:, 1]

            def f1c(tc):
                pr = np.where((pred_in == 4) & (pin >= tc), c, pred_in)
                tp = ((pr == c) & (y[tr] == c)).sum()
                return 2 * tp / max(1, (pr == c).sum() + (y[tr] == c).sum())
            tc = max(OVR_T, key=lambda v: (f1c(v), v))
            info['ovr_' + L.CLASSES[c]] = tc
            add_in[c], add_te[c] = np.where(pin >= tc, pin - tc, -1), np.where(pte >= tc, pte - tc, -1)
        for pred, add in ((pred_te, add_te),):
            M = np.stack([add[1], add[2], add[3]], 1)
            k = M.argmax(1)
            relabel = (pred == 4) & (M.max(1) >= 0)
            pred[relabel] = k[relabel] + 1
        return te, pred_te, info
    # per-class scale on A-D probabilities (coordinate ascent on the inner predictions), then the global rule
    sc = np.ones(4)
    grid = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]

    def score(sc_, t):
        Q = inner.copy()
        Q[:, :4] *= sc_
        return L.macro_tracks(L.decide(Q, t), y[tr])
    t = max(L.TS, key=lambda t: (score(sc, t), t))
    for _ in range(2):
        for c in range(4):
            best = max(grid, key=lambda g: (score(np.where(np.arange(4) == c, g, sc), t), -abs(g - 1)))
            sc[c] = best
        t = max(L.TS, key=lambda t: (score(sc, t), t))
    Q = Pte.copy()
    Q[:, :4] *= sc
    return te, L.decide(Q, t), {'t': t, 'scale': sc.tolist()}


def evaluate(d, cols, kind='gbm', rule='global', cols2=None):
    X, y, s = d['X'][:, cols], d['y'], d['s']
    X2 = d['X'][:, cols2] if cols2 else None
    res = Parallel(n_jobs=8)(delayed(fold)(kind, X, y, s, sess, rule, X2) for sess in sorted(set(s)))
    pred = np.full(len(y), 4)
    info = {}
    for (te, p, inf), sess in zip(res, sorted(set(s))):
        pred[te] = p
        info[sess] = inf
    return pred, info


def to_preds(rows, pred):
    by_q = collections.defaultdict(dict)
    for r, k in zip(rows, pred):
        by_q[r['qid']][r['person']] = {'class': L.CLASSES[k], 'start_s': 0.0, 'end_s': float(r['W'])}
    return by_q


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--variants', default='base,phase,bc,d,all,all_scaled')
    x = a.parse_args()
    assert C.VERSION == 'v2'
    OUT.mkdir(exist_ok=True)
    d = build(OUT / 'features_train.pkl')
    names = d['names']
    frozen = json.loads((C.RUN / 'learned/frozen_receipt_v2.json').read_text())['features']
    groups = dict(base=frozen,
                  phase=frozen + [n for n in names if n.startswith('phase_')],
                  bc=frozen + [n for n in names if n.startswith(('ust_', 'entered', 'aspect_'))],
                  d=frozen + [n for n in names if n in ('follow_frac', 'led_frac', 'approach_frac', 'cross', 'n_close_max')],
                  all=[n for n in names if not n.startswith('c4_')])
    groups['all_scaled'] = groups['all']
    groups['base_scaled'] = frozen
    groups['lite'] = groups['phase'] + ['ust_edge_min', 'ust_person_min', 'aspect_ust_near', 'n_close_max', 'approach_frac']
    tracks, w, intervals = S.load()
    train_q = {q for q, t in tracks.items() if t['cohort'] == 'development'}
    ttracks = {q: tracks[q] for q in train_q}
    cl = B.clusters(w, train_q)
    people, report = {}, {}
    for v in x.variants.split(','):
        g, _, kind = v.partition('@')
        ovr = g.startswith('ovr_')  # ovr_<main group>: main model on that group + B/C/D detectors on all features
        g = g[4:] if ovr else g
        cols = [names.index(n) for n in groups[g]]
        cols2 = [names.index(n) for n in groups['all']] if ovr else None
        pred, info = evaluate(d, cols, kind=kind or 'gbm', rule='ovr' if ovr else ('scaled' if g.endswith('_scaled') else 'global'), cols2=cols2)
        preds = to_preds(d['rows'], pred)
        recs, _ = S.gold_records({q: preds.get(q, {}) for q in train_q}, ttracks, w)
        people[v] = B.people_records(recs, w, intervals, train_q)
        rep = S.metrics(recs, w, intervals, train_q)
        report[v] = dict(features=len(cols), thresholds=info, summary={k: rep['summary'][k] for k in ('macro_f1_ABCD', 'violation_f1', 'false_alarm_rate')},
                         f1={c: rep['classes'][c]['f1'] for c in 'ABCD'},
                         correct={c: sum(r['gold'] == c and r['prediction'] == c for r in people[v]) for c in 'ABCDE'},
                         predicted={c: sum(r['prediction'] == c for r in people[v]) for c in 'ABCD'})
        (OUT / f'{v}_train_loso_predictions.jsonl').write_text(''.join(json.dumps(dict(qid=q, cond='C4', W=int(tracks[q]['W']), text=json.dumps(p))) + '\n' for q, p in preds.items()))
        r = report[v]
        print(f"{v:<12} feats {len(cols):2d}  macro {100 * r['summary']['macro_f1_ABCD']:5.1f}  " +
              '  '.join(f"{c} {100 * (r['f1'][c] or 0):4.1f} ({r['correct'][c]}/{r['predicted'].get(c, '-')})" for c in 'ABCD') +
              f"  FA {100 * r['summary']['false_alarm_rate']:4.1f}", flush=True)
    # paired cluster bootstrap vs base (same resamples)
    conf = {k: B.counts(p, cl) for k, p in people.items()}
    rng = np.random.default_rng(0)
    k = next(iter(conf.values())).shape[0]
    draws = rng.integers(0, k, size=(2000, k))
    boot = {n: B.metric_vec(m[draws].sum(1)) for n, m in conf.items()}
    if 'base' in boot:
        for v in boot:
            if v == 'base':
                continue
            report[v]['paired_vs_base'] = {mt: dict(point=float(np.mean(boot[v][mt] - boot['base'][mt])), lo=float(np.percentile(boot[v][mt] - boot['base'][mt], 2.5)),
                                                    hi=float(np.percentile(boot[v][mt] - boot['base'][mt], 97.5))) for mt in ('B', 'C', 'D', 'macro_ABCD', 'false_alarm')}
            pv = report[v]['paired_vs_base']
            print(f'{v:<12} vs base: ' + '  '.join(f"{mt} {100 * pv[mt]['point']:+5.1f} [{100 * pv[mt]['lo']:+5.1f},{100 * pv[mt]['hi']:+5.1f}]" for mt in pv))
    (OUT / f'report_{x.variants.replace(",", "_")}.json').write_text(json.dumps(report, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
