"""Trained layer on top of Qwen (decision + confidence + four probes), v2 benchmark.

features  parse RUN/qwen_layer/out_lp_*.jsonl -> qwen_features.json (per window|person) and check that the C4 answers
          equal the earlier zero-shot runs where those exist (v1 sessions, test sessions).
dev       leave-one-session-out on the 27 TRAINING sessions only: Qwen-only layer and hybrid (frozen step-3 track
          features + Qwen features), paired against zero-shot C4 and against step 3 on the same windows.
freeze    fit one named design on all training sessions, pick the threshold by leave-one-session-out on training
          (same rule as leakfree_confirm.py), write a hashed receipt, THEN compute test predictions. Refuses to rerun.
Qwen inputs per person: q_A..q_E (class probabilities at the class letter of the scored C4 answer) and
p_A..p_D (probability of "yes" for each probe; 32 s windows: max over the four parts). Missing values stay NaN.
Usage: LEAKFREE_VERSION=v2 leakfree_qwen_layer.py features | dev | freeze NAME [--force]
"""
import argparse
import collections
import datetime
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402
import leakfree_learned as L  # noqa: E402
import leakfree_score as S  # noqa: E402
import leakfree_bootstrap as B  # noqa: E402
import leakfree_bcd as BCD  # noqa: E402

OUT = C.RUN / 'qwen_layer'
QF = ['q_A', 'q_B', 'q_C', 'q_D', 'q_E', 'p_A', 'p_B', 'p_C', 'p_D']
DESIGNS = {  # name -> (track features?, model kind)
    'qwen_only_gbm': (False, 'gbm'),
    'qwen_only_logreg': (False, 'logreg'),
    'hybrid_gbm': (True, 'gbm'),
}


def out_rows():
    rows = {}
    for p in sorted(OUT.glob('out_lp_*.jsonl')):
        for r in C.readrows(p):
            rows[r['qid']] = r
    return rows


def person_features(r):
    feats = {}
    cps = r.get('class_probs') or {}
    probes = r.get('probes') or {}
    parts = probes if isinstance(probes, list) else [probes]
    ids = set(cps) | {p for part in parts for p in part}
    for p in ids:
        f = {k: math.nan for k in QF}
        d = (cps.get(p) or {}).get('p')
        if d:
            for c in 'ABCDE':
                f[f'q_{c}'] = float(d[c]) if d.get(c) is not None else math.nan
        for c in 'ABCD':
            vals = [((part.get(p) or {}).get('probs') or {}).get(c, {}).get('p_yes') for part in parts]
            vals = [v for v in vals if v is not None]
            if vals:
                f[f'p_{c}'] = float(max(vals))
        feats[p] = f
    return feats


def features():
    rows = out_rows()
    tracks = {t['qid']: t for t in json.loads(C.TRACKS.read_text())['windows']}
    out, rep = {}, collections.Counter()
    ref = {}
    for name in ('out_qwen_bf16.jsonl', 'out_qwen_bf16_v2.jsonl'):
        for r in C.readrows(C.RUN / name):
            ref[r['qid']] = r['text']
    for q, t in tracks.items():
        r = rows.get(q)
        if r is None:
            rep['missing_window'] += 1
            continue
        if q in ref:
            rep['compared_to_zero_shot'] += 1
            rep['identical_text'] += r['text'] == ref[q]
            try:
                rep['identical_parsed'] += json.loads(r['text']) == json.loads(ref[q])
            except (json.JSONDecodeError, TypeError):
                pass
        pf = person_features(r)
        for p in t['ids']:
            f = pf.get(p)
            rep['people'] += 1
            if f is None or all(math.isnan(v) for v in f.values()):
                rep['people_without_qwen_features'] += 1
                f = {k: math.nan for k in QF}
            rep['people_with_class_probs'] += not math.isnan(f['q_E'])
            rep['people_with_all_probes'] += all(not math.isnan(f[f'p_{c}']) for c in 'ABCD')
            out[f'{q}|{p}'] = f
        probes = r.get('probes') or {}
        for part in (probes if isinstance(probes, list) else [probes]):
            for v in part.values():
                rep['probe_calls'] += 1
                rep['probe_valid'] += bool(v.get('valid'))
    OUT.mkdir(exist_ok=True)
    (OUT / 'qwen_features.json').write_text(json.dumps(out) + '\n')
    (OUT / 'features_report.json').write_text(json.dumps(dict(rep), indent=1) + '\n')
    print(json.dumps(dict(rep), indent=1))


def zero_shot_preds(qids):
    rows = out_rows()
    preds = {}
    for q in qids:
        try:
            preds[q] = json.loads(rows[q]['text'])
        except (KeyError, json.JSONDecodeError, TypeError):
            preds[q] = {}
    return preds


def design_matrix(base_rows, base_X, base_names, qf, use_tracks):
    Q = np.array([[qf.get(f"{r['qid']}|{r['person']}", {}).get(k, math.nan) for k in QF] for r in base_rows])
    if use_tracks:
        return np.hstack([base_X, Q]), base_names + QF
    return Q, list(QF)


def logit_safe(X):
    """for logistic regression: log-probabilities with a floor, missing -> floor"""
    return np.log(np.clip(np.nan_to_num(X, nan=1e-6), 1e-6, 1.0))


def dev():
    d = BCD.build(C.RUN / 'bcd' / 'features_train.pkl')
    frozen = json.loads((C.RUN / 'learned/frozen_receipt_v2.json').read_text())['features']
    cols = [d['names'].index(n) for n in frozen]
    qf = json.loads((OUT / 'qwen_features.json').read_text())
    tracks, w, intervals = S.load()
    train_q = {q for q, t in tracks.items() if t['cohort'] == 'development'}
    ttracks = {q: tracks[q] for q in train_q}
    cl = B.clusters(w, train_q)
    people, report = {}, {}

    def score(name, preds):
        recs, _ = S.gold_records({q: preds.get(q, {}) for q in train_q}, ttracks, w)
        people[name] = B.people_records(recs, w, intervals, train_q)
        rep = S.metrics(recs, w, intervals, train_q)
        report[name] = dict(summary={k: rep['summary'][k] for k in ('macro_f1_ABCD', 'violation_f1', 'false_alarm_rate')},
                            correct={c: sum(r['gold'] == c and r['prediction'] == c for r in people[name]) for c in 'ABCD'},
                            predicted={c: sum(r['prediction'] == c for r in people[name]) for c in 'ABCD'})
        r = report[name]
        print(f"{name:<18} macro {100 * r['summary']['macro_f1_ABCD']:5.1f}  " +
              '  '.join(f"{c} {r['correct'][c]}/{r['predicted'][c]}" for c in 'ABCD') + f"  FA {100 * r['summary']['false_alarm_rate']:4.1f}", flush=True)

    score('zero_shot', zero_shot_preds(train_q))
    score('step3', {r['qid']: json.loads(r['text']) for r in C.readrows(C.RUN / 'bcd' / 'base_train_loso_predictions.jsonl')})
    for name, (use_tracks, kind) in DESIGNS.items():
        X, names = design_matrix(d['rows'], d['X'][:, cols], frozen, qf, use_tracks)
        if kind == 'logreg':
            X = logit_safe(X) if not use_tracks else np.hstack([X[:, :len(frozen)], logit_safe(X[:, len(frozen):])])
        dd = dict(X=X, y=d['y'], s=d['s'])
        pred, info = BCD.evaluate(dd, list(range(X.shape[1])), kind=kind)
        preds = BCD.to_preds(d['rows'], pred)
        (OUT / f'{name}_train_loso_predictions.jsonl').write_text(''.join(json.dumps(dict(qid=q, cond='C4', W=int(tracks[q]['W']), text=json.dumps(p))) + '\n' for q, p in preds.items()))
        score(name, preds)
        report[name]['thresholds'] = info
    conf = {k: B.counts(p, cl) for k, p in people.items()}
    rng = np.random.default_rng(0)
    k = next(iter(conf.values())).shape[0]
    draws = rng.integers(0, k, size=(2000, k))
    boot = {n: B.metric_vec(m[draws].sum(1)) for n, m in conf.items()}
    for v in DESIGNS:
        for base in ('zero_shot', 'step3'):
            dlt = {mt: boot[v][mt] - boot[base][mt] for mt in ('A', 'B', 'C', 'D', 'macro_ABCD', 'false_alarm')}
            report[v][f'vs_{base}'] = {mt: dict(lo=float(np.percentile(x, 2.5)), hi=float(np.percentile(x, 97.5))) for mt, x in dlt.items()}
            print(f'{v:<18} vs {base:<9}: ' + '  '.join(f"{mt} [{100 * np.percentile(x, 2.5):+5.1f},{100 * np.percentile(x, 97.5):+5.1f}]" for mt, x in dlt.items()))
    (OUT / 'dev_report.json').write_text(json.dumps(report, indent=1, default=float) + '\n')


def freeze(name, force):
    use_tracks, kind = DESIGNS[name]
    receipt_p = OUT / f'frozen_receipt_{name}.json'
    if receipt_p.exists() and not force:
        sys.exit('already frozen and evaluated; refusing to rerun')
    rows, names, X, y, s, tracks, w, intervals = L.build()
    rec3 = json.loads((C.RUN / 'learned/frozen_receipt_v2.json').read_text())
    keep = [names.index(n) for n in rec3['features']]
    Xb = X[:, keep]
    qf = json.loads((OUT / 'qwen_features.json').read_text())
    Xd, dnames = design_matrix(rows, Xb, rec3['features'], qf, use_tracks)
    tf = (lambda Z: Z) if kind != 'logreg' else (
        (lambda Z: np.hstack([Z[:, :len(rec3['features'])], logit_safe(Z[:, len(rec3['features']):])])) if use_tracks else logit_safe)
    Xd = tf(Xd)
    P = np.zeros((len(y), 5))
    for sess in sorted(set(s)):
        tr, te = s != sess, s == sess
        P[te] = L.proba_full(L.model(kind).fit(Xd[tr], y[tr]), Xd[te])
    t = max(L.TS, key=lambda t: (L.macro_tracks(L.decide(P, t), y), t))
    m = L.model(kind).fit(Xd, y)
    files = [Path(__file__), Path(L.__file__), Path(C.__file__), Path(BCD.__file__), C.TRACKS, OUT / 'qwen_features.json'] + sorted(OUT.glob('out_lp_*.jsonl'))
    receipt = dict(design=name, kind=kind, track_features=use_tracks, features=dnames, threshold=t, train_sessions=sorted(set(s.tolist())),
                   test_sessions=sorted(C.CONF), frozen_at=datetime.datetime.now().isoformat(timespec='seconds'), train_tracks=len(y),
                   sha256={str(f.relative_to(C.ROOT)): C.sha(f) for f in files}, test_labels_read=False)
    receipt_p.write_text(json.dumps(receipt, indent=1) + '\n')
    print('frozen', name, 'threshold', t)
    zones = [n[len('zone_'):] for n in rec3['features'] if n.startswith('zone_')]
    out_rows_ = []
    for q, tr_ in sorted(tracks.items()):
        if tr_['cohort'] != 'confirmation':
            continue
        feats = L.track_features(tr_, {}, zones)
        ps = list(feats)
        obj = {}
        if ps:
            fake = [dict(qid=q, person=p) for p in ps]
            Xt = np.array([[feats[p][n] for n in rec3['features']] for p in ps])
            Xq, _ = design_matrix(fake, Xt, rec3['features'], qf, use_tracks)
            Pc = L.proba_full(m, tf(Xq))
            for p, k in zip(ps, L.decide(Pc, t)):
                obj[p] = {'class': L.CLASSES[k], 'start_s': 0.0, 'end_s': float(tr_['W'])}
        out_rows_.append(dict(qid=q, cond='C4', W=int(tr_['W']), text=json.dumps(obj)))
    cp = OUT / f'{name}_test_predictions.jsonl'
    cp.write_text(''.join(json.dumps(r) + '\n' for r in out_rows_))
    receipt['test_predictions_sha256'] = C.sha(cp)
    receipt_p.write_text(json.dumps(receipt, indent=1) + '\n')
    print('wrote', cp)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('cmd', choices=['features', 'dev', 'freeze'])
    a.add_argument('name', nargs='?')
    a.add_argument('--force', action='store_true')
    x = a.parse_args()
    assert C.VERSION == 'v2'
    if x.cmd == 'freeze':
        freeze(x.name, x.force)
    else:
        {'features': features, 'dev': dev}[x.cmd]()
