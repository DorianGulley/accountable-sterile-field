"""Freeze the step-3 design on development, then apply it ONCE to confirmation.

Frozen design (chosen on development only, after the variants in docs/leakfree_benchmark.md):
  HistGradientBoosting (leakfree_learned.model('gbm')), no zero-shot C4 features, v1 tracks (detector 0.5).
  Trained on all 5 development sessions. Decision threshold t picked by leave-one-session-out over the
  development sessions with the same rule as leakfree_learned.loso.
Order of operations: fit + choose t -> write learned/frozen_receipt.json (hashes) -> compute confirmation
features from tracks.json only -> write predictions -> only then load gold to score.
Usage: [LEAKFREE_VERSION=v2] leakfree_confirm.py   (refuses to run twice unless --force)
v2: same design retrained on the 27 v2 training sessions; predictions for the 18 test sessions only.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402
import leakfree_learned as L  # noqa: E402

KIND, DROP = 'gbm', 'c4_'
OUT = C.RUN / 'learned'


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--force', action='store_true')
    x = a.parse_args()
    v2 = C.VERSION == 'v2'
    assert C.TRACKS.name == ('tracks_v2.json' if v2 else 'tracks.json'), 'frozen design uses detector-0.5 tracks'
    sfx = '_v2' if v2 else ''
    receipt_p = OUT / f'frozen_receipt{sfx}.json'
    if receipt_p.exists() and not x.force:
        sys.exit('confirmation already evaluated; refusing to rerun (use --force only for an exact replay)')
    rows, names, X, y, s, tracks, w, intervals = L.build()
    keep = [i for i, n in enumerate(names) if not n.startswith(DROP)]
    names, X = [names[i] for i in keep], X[:, keep]
    P = np.zeros((len(y), 5))
    for sess in sorted(set(s)):
        tr, te = s != sess, s == sess
        P[te] = L.proba_full(L.model(KIND).fit(X[tr], y[tr]), X[te])
    t = max(L.TS, key=lambda t: (L.macro_tracks(L.decide(P, t), y), t))
    m = L.model(KIND).fit(X, y)
    files = [Path(__file__), Path(L.__file__), Path(C.__file__), Path(L.S.__file__), C.TRACKS]
    if not v2:
        files.append(OUT / 'gbm_no_c4__dev_predictions.jsonl')
    receipt = dict(version=C.VERSION, train_sessions=sorted(set(s.tolist())), test_sessions=sorted(C.CONF), frozen_at=datetime.datetime.now().isoformat(timespec='seconds'), model=KIND, dropped=DROP, threshold=t,
                   features=names, train_tracks=len(y), sha256={str(f.relative_to(C.ROOT)): C.sha(f) for f in files},
                   confirmation_labels_read=False)
    receipt_p.write_text(json.dumps(receipt, indent=1) + '\n')
    print('frozen: threshold', t, '| features', len(names))

    zones = [n[len('zone_'):] for n in names if n.startswith('zone_')]
    conf = {q: tr_ for q, tr_ in tracks.items() if tr_['cohort'] == 'confirmation'}
    out_rows = []
    for q, tr_ in sorted(conf.items()):
        feats = L.track_features(tr_, {}, zones)
        ps = list(feats)
        obj = {}
        if ps:
            Xc = np.array([[feats[p][n] for n in names] for p in ps])
            Pc = L.proba_full(m, Xc)
            for p, k in zip(ps, L.decide(Pc, t)):
                obj[p] = dict(**{'class': L.CLASSES[k]}, start_s=0.0, end_s=float(tr_['W']))
        out_rows.append(dict(qid=q, cond='C4', W=int(tr_['W']), text=json.dumps(obj)))
    cp = OUT / f'gbm_no_c4__confirmation_predictions{sfx}.jsonl'
    cp.write_text(''.join(json.dumps(r) + '\n' for r in out_rows))
    both = cp
    if not v2:
        both = OUT / 'gbm_no_c4__dev_loso_plus_confirmation_frozen.jsonl'
        both.write_text((OUT / 'gbm_no_c4__dev_predictions.jsonl').read_text() + cp.read_text())
    receipt['confirmation_predictions_sha256'] = C.sha(cp)
    receipt_p.write_text(json.dumps(receipt, indent=1) + '\n')
    print('wrote', cp, 'and', both)


if __name__ == '__main__':
    main()
