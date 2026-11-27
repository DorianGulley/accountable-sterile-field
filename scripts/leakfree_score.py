"""Leak-free benchmark scorer and leak audit. Gold and supplied boxes are read ONLY here.

Association (scoring only): each of our tracks is assigned to the gold person whose supplied boxes
(all sources) it overlaps best: mean overlap() over >= 3 shared frames (horizontal IoU x containment
in the padded amodal supplied box); match requires >= MATCH_MIN. A gold person can own several
fragments; it is flagged if any fragment predicts a breach (largest such fragment gives class/times).
A gold person without a matched track is scored as predicted E ("unmatched": a real pipeline would
not see them). Breach predictions on unmatched tracks are reported separately (not in the gold
denominators, because the kit lists only its own people).

Usage
  leakfree_score.py coverage                         association + coverage + leak audit
  leakfree_score.py score PRED.jsonl [--name N]      per-class metrics for predictions keyed by our IDs
  leakfree_score.py score-original                   the kit's original (leaky-input) C4 on the same windows
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402

sys.path.insert(0, str(C.KIT.parent))
import analyze_baseline as A  # noqa: E402  frozen run-006 copy

MATCH_MIN = 0.3


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def load():
    tracks = {t['qid']: t for t in json.loads(C.TRACKS.read_text())['windows']}
    w = C.windows(set(C.DEV + C.CONF))
    intervals = json.loads((C.KIT / 'data/gold_intervals_full.json').read_text())
    return tracks, w, intervals


PAD = 0.15  # supplied boxes are amodal (extend behind occluders); ours cover the visible body


def overlap(gold_box, ours):
    """Visible-vs-amodal match score: horizontal IoU x fraction of our box inside the padded gold box."""
    g, o = gold_box, ours
    xi = max(0, min(g[2], o[2]) - max(g[0], o[0]))
    xu = max(g[2], o[2]) - min(g[0], o[0])
    pw, ph = PAD * (g[2] - g[0]), PAD * (g[3] - g[1])
    G = [g[0] - pw, g[1] - ph, g[2] + pw, g[3] + ph]
    ix = max(0, min(G[2], o[2]) - max(G[0], o[0]))
    iy = max(0, min(G[3], o[3]) - max(G[1], o[1]))
    area = max(1, (o[2] - o[0]) * (o[3] - o[1]))
    return (xi / xu if xu > 0 else 0) * (ix * iy / area)


def associate(t, x):
    ours = collections.defaultdict(dict)
    for b in t['boxes']:
        ours[b['P']][b['frame_index']] = [b['x1'], b['y1'], b['x2'], b['y2']]
    gold = collections.defaultdict(dict)
    for r in x['boxes'].itertuples():
        gold[r.P][r.frame_index] = [r.x1, r.y1, r.x2, r.y2]
    g_ids, t_ids = list(x['ids']), list(t['ids'])
    m, best = collections.defaultdict(list), {}
    for k in t_ids:
        scores = []
        for g in g_ids:
            shared = [f for f in ours[k] if f in gold[g]]
            if len(shared) >= 3:
                scores.append((float(np.mean([overlap(gold[g][f], ours[k][f]) for f in shared])), len(shared), g))
        if scores:
            v, n, g = max(scores)
            best[k] = round(v, 3)
            if v >= MATCH_MIN:
                m[g].append((n, k))
    # Fragments of one gold person, largest overlap first.
    return {g: [k for _, k in sorted(v, reverse=True)] for g, v in m.items()}, best


def combine(fragments, p):
    """Gold-person prediction from its track fragments: breach if any fragment flags one
    (largest such fragment decides the class and times); else E."""
    for k in fragments:
        v = p.get(k, {})
        if v.get('class', 'E') != 'E':
            return v
    return dict(cls='E')


def gold_records(preds, tracks, w):
    """Map predictions keyed by our IDs onto gold IDs; unmatched gold people -> E."""
    records, extra = [], collections.Counter()
    for q, t in tracks.items():
        x = w[q]
        m, _ = associate(t, x)
        p = preds.get(q, {})
        out = {}
        for g in x['ids']:
            out[g] = combine(m[g], p) if g in m else dict(cls='E')
            out[g] = {'class': out[g].get('class', out[g].get('cls', 'E')), 'start_s': out[g].get('start_s'),
                      'end_s': out[g].get('end_s')}
        for k in set(t['ids']) - {k for v in m.values() for k in v}:
            if p.get(k, {}).get('class', 'E') != 'E':
                extra[p[k]['class']] += 1
        records.append(dict(qid=q, cond='C4', W=x['W'], text=json.dumps(out)))
    return records, dict(extra)


def metrics(records, w, intervals, qids):
    people, units, failures = A.evaluate([r for r in records if r['qid'] in qids], {q: w[q] for q in sorted(qids)}, intervals, ['C4'])
    s = A.summary(people, units)
    cls = {c: A.class_metrics(people, c) for c in A.CLASSES}
    s['macro_f1_ABCD'] = sum((cls[c]['f1'] or 0) for c in 'ABCD') / 4
    s['macro_f1_ABCDE'] = sum((cls[c]['f1'] or 0) for c in 'ABCDE') / 5
    return dict(summary=s, classes=cls, failures=len(failures))


def cohorts(tracks):
    return {c: {q for q, t in tracks.items() if t['cohort'] == c} for c in ('development', 'confirmation')}


def coverage():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tracks, w, intervals = load()
    cov = collections.defaultdict(collections.Counter)
    feats = []
    for q, t in tracks.items():
        x = w[q]
        m, best = associate(t, x)
        ours = collections.defaultdict(dict)
        for b in t['boxes']:
            ours[b['P']][b['frame_index']] = b
        for g in x['ids']:
            cls = x['gold'][g]
            cov[cls]['people'] += 1
            cov[cls]['matched'] += g in m
            if cls != 'E':
                fr = [f for f in range(x['s0'], x['s0'] + x['N'])
                      if any(a - .2 <= (f - x['s0']) / 5 <= e + .2 for a, e in intervals[q][g])]
                cov[cls]['interval_frames'] += len(fr)
                cov[cls]['interval_frames_tracked'] += sum(any(f in ours[k] for k in m.get(g, [])) for f in fr)
            if g in m:
                bs = list(ours[m[g][0]].values())
                h = np.array([b['y2'] - b['y1'] for b in bs])
                feats.append(dict(session=x['session'], y=int(cls != 'E'),
                                  f=[len(bs), h.mean(), np.std(np.diff(h)) if len(h) > 2 else 0]))
    out = dict(coverage={k: dict(v) for k, v in cov.items()}, match_min=MATCH_MIN)
    # Leak audit: the same three box statistics that reached AUC 0.79-0.85 on the supplied tracks.
    dev = [r for r in feats if r['session'] in C.DEV]
    X, y, s = np.array([r['f'] for r in dev]), np.array([r['y'] for r in dev]), np.array([r['session'] for r in dev])
    score, used = np.zeros(len(y)), np.zeros(len(y), bool)
    for sess in C.DEV:
        tr, te = s != sess, s == sess
        if not te.any() or len(set(y[tr])) < 2:
            continue
        mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced')).fit(X[tr], y[tr])
        score[te], used[te] = mdl.predict_proba(X[te])[:, 1], True
    ok = used.any() and len(set(y[used])) == 2
    out['leak_probe_box_stats_dev'] = dict(auc=round(roc_auc_score(y[used], score[used]), 3) if ok else None, n=int(used.sum()),
                                           positives=int(y[used].sum()),
                                           reference_auc_on_supplied_tracks='0.787 (logreg, same features)')
    (C.RUN / ('coverage_audit_v2.json' if C.VERSION == 'v2' else 'coverage_audit.json')).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


def score(pred_path, name):
    tracks, w, intervals = load()
    preds = {}
    for r in C.readrows(pred_path):
        try:
            preds[r['qid']] = json.loads(r['text']) if isinstance(r['text'], str) else r['text']
        except (json.JSONDecodeError, TypeError):
            preds[r['qid']] = {}
    records, extra = gold_records(preds, tracks, w)
    rep = {c: metrics(records, w, intervals, qs) for c, qs in cohorts(tracks).items()}
    rep['unmatched_track_breach_predictions'] = extra
    out = C.RUN / 'scores'
    out.mkdir(exist_ok=True)
    (out / f'{name}.json').write_text(json.dumps(rep, indent=1) + '\n')
    show(name, rep)


def score_original():
    tracks, w, intervals = load()
    p = json.loads((C.KIT.parent / 'protocol.json').read_text())
    for key, name in (('reference_predictions', 'original_C4_leaky_inputs'), ('starting_predictions', 'original_C4+C_supplement_leaky_inputs')):
        recs = [r for r in C.readrows(p[key]) if r['cond'] == 'C4' and r['qid'] in tracks]
        rep = {c: metrics(recs, w, intervals, qs) for c, qs in cohorts(tracks).items()}
        (C.RUN / 'scores').mkdir(exist_ok=True)
        (C.RUN / 'scores' / f'{name}.json').write_text(json.dumps(rep, indent=1) + '\n')
        show(name, rep)


def show(name, rep):
    fmt = lambda v: '—' if v is None else f'{v * 100:.1f}'  # noqa: E731
    for c in ('development', 'confirmation'):
        r = rep[c]
        print(f"{name:<40} {c:<12} acc {fmt(r['summary']['accuracy'])}  " +
              '  '.join(f"{k} {fmt(r['classes'][k]['f1'])} (n={r['classes'][k]['support']})" for k in 'ABCDE') +
              f"  A-D macro {fmt(r['summary']['macro_f1_ABCD'])}")


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode', choices=['coverage', 'score', 'score-original'])
    a.add_argument('pred', nargs='?')
    a.add_argument('--name', default=None)
    x = a.parse_args()
    if x.mode == 'coverage':
        coverage()
    elif x.mode == 'score':
        score(Path(x.pred), x.name or Path(x.pred).stem)
    else:
        score_original()
