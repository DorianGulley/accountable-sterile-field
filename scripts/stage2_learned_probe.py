"""Step 4 feasibility probe: is there person-level breach signal in supplied, leak-resistant inputs?

Development sessions only (S017 S035 S037 S041 S060; 304 windows). Leave-one-session-out.
Feature sets (label-free inputs from the benchmark kit):
  zone      per-frame supplied zone membership: fractions, transitions, phase, crowding
  zone_skel the same, but only on frames where the person has a tracker (skel) box
  leak      box provenance proxies (box count, mean height, height jitter) on ALL supplied boxes;
            reported only to measure the gt-box leak, never used as a candidate
Reports ROC AUC and average precision for breach-vs-E and A-vs-rest.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / 'notebooks/qwen_benchmark_runs/multiclass-physical-subset-006/kit/data/inputs_full_min0.4.pkl'
DEV = ['S017', 'S035', 'S037', 'S041', 'S060']
ZONES = ['scrub', 'outside', 'anesthesia', 'patient', 'mayo_stand', 'back_table']
STERILE = {'scrub', 'patient', 'mayo_stand', 'back_table'}
PHASES = ['surgery', 'prep', 'other']


def zone_feats(x, p, frames):
    z = x['zfr'].get(p, {})
    seq = [z[f] for f in sorted(z) if f in frames]
    if not seq:
        return None
    others = [q for q in x['ids'] if q != p]
    f = [seq.count(k) / len(seq) for k in ZONES]
    f += [sum(a != b for a, b in zip(seq, seq[1:])), sum((a in STERILE) != (b in STERILE) for a, b in zip(seq, seq[1:]))]
    f += [float(seq[0] in STERILE), float(seq[-1] in STERILE)]
    same = [sum(x['zfr'].get(q, {}).get(fr) == z[fr] for q in others) for fr in sorted(z) if fr in frames]
    ster = [sum(x['zfr'].get(q, {}).get(fr) in STERILE for q in others) for fr in sorted(z) if fr in frames]
    f += [np.mean(same), np.mean(ster), len(x['ids']), x['W']]
    f += [float(x['phase'] == ph) for ph in PHASES]
    return f


def leak_feats(x, p):
    b = x['boxes'][x['boxes'].P == p]
    h = (b.y2 - b.y1).values
    return [len(b), float(np.mean(h)) if len(h) else 0, float(np.std(np.diff(h))) if len(h) > 2 else 0]


def build():
    w = pickle.load(open(PKL, 'rb'))
    rows = []
    for q, x in w.items():
        if x['session'] not in DEV:
            continue
        b = x['boxes']
        allf = set(range(x['s0'], x['s0'] + x['W'] * 5 + 1)) | set(b.frame_index)
        for p in x['ids']:
            skel = set(b[(b.P == p) & (b.src == 'skel')].frame_index)
            rows.append(dict(qid=q, session=x['session'], person=p, gold=x['gold'][p],
                             zone=zone_feats(x, p, allf), zone_skel=zone_feats(x, p, skel) if skel else None,
                             leak=leak_feats(x, p)))
    return rows


def loso(rows, key, target, model):
    rows = [r for r in rows if r[key] is not None]
    X = np.array([r[key] for r in rows], float)
    y = np.array([target(r['gold']) for r in rows], int)
    s = np.array([r['session'] for r in rows])
    score = np.zeros(len(y))
    for sess in DEV:
        tr, te = s != sess, s == sess
        m = model()
        m.fit(X[tr], y[tr])
        score[te] = m.predict_proba(X[te])[:, 1]
    return dict(n=len(y), positives=int(y.sum()), auc=round(roc_auc_score(y, score), 3),
                ap=round(average_precision_score(y, score), 3), base_rate=round(y.mean(), 3)), score, rows


MODELS = {'logreg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
          'gbm': lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=.05, class_weight='balanced')}

if __name__ == '__main__':
    rows = build()
    out = {}
    for key in ('zone', 'zone_skel', 'leak'):
        for tname, t in (('breach_vs_E', lambda g: g != 'E'), ('A_vs_rest', lambda g: g == 'A')):
            for mname, m in MODELS.items():
                r, _, _ = loso(rows, key, t, m)
                out[f'{key}|{tname}|{mname}'] = r
                print(f'{key:<10} {tname:<12} {mname:<7} {r}')
    run = ROOT / 'notebooks/qwen_benchmark_runs/gold-guided-extraction-001/stage2'
    (run / 'learned_probe.json').write_text(json.dumps(out, indent=1) + '\n')
    sys.exit(0)
