"""Qwen trained-layer experiment, local preparation (no labels enter any Qwen request).

shortlist : classifier A-D score per tracked person. Training sessions: out-of-fold (leave-one-session-out, the
            frozen step-3 design). Test sessions: the frozen step-3 model refit exactly as leakfree_confirm.py does
            (checked against its saved predictions). Writes RUN/qwen_layer/scores.json.
Usage: LEAKFREE_VERSION=v2 leakfree_qwen_prep.py scores
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402
import leakfree_learned as L  # noqa: E402

OUT = C.RUN / 'qwen_layer'
KIND, DROP = 'gbm', 'c4_'


def frozen_xy():
    rows, names, X, y, s, tracks, w, intervals = L.build()
    keep = [i for i, n in enumerate(names) if not n.startswith(DROP)]
    rec = json.loads((C.RUN / 'learned/frozen_receipt_v2.json').read_text())
    names = [names[i] for i in keep]
    assert names == rec['features'], 'feature list differs from the frozen receipt'
    return rows, names, X[:, keep], y, s, tracks, rec


def scores():
    rows, names, X, y, s, tracks, rec = frozen_xy()
    P = np.zeros((len(y), 5))
    for sess in sorted(set(s)):
        tr, te = s != sess, s == sess
        P[te] = L.proba_full(L.model(KIND).fit(X[tr], y[tr]), X[te])
    out = {f"{r['qid']}|{r['person']}": float(P[i, :4].max()) for i, r in enumerate(rows)}
    m = L.model(KIND).fit(X, y)
    zones = [n[len('zone_'):] for n in names if n.startswith('zone_')]
    saved = {r['qid']: json.loads(r['text']) for r in C.readrows(C.RUN / 'learned/gbm_no_c4__confirmation_predictions_v2.jsonl')}
    agree = total = 0
    for q, t in tracks.items():
        if t['cohort'] != 'confirmation':
            continue
        feats = L.track_features(t, {}, zones)
        ps = list(feats)
        if not ps:
            continue
        Pc = L.proba_full(m, np.array([[feats[p][n] for n in names] for p in ps]))
        for p, pr, k in zip(ps, Pc, L.decide(Pc, rec['threshold'])):
            out[f'{q}|{p}'] = float(pr[:4].max())
            agree += saved[q][p]['class'] == L.CLASSES[k]
            total += 1
    assert agree == total, f'refit disagrees with frozen predictions ({agree}/{total})'
    OUT.mkdir(exist_ok=True)
    (OUT / 'scores.json').write_text(json.dumps(out) + '\n')
    print('scores', len(out), '| test refit matches frozen predictions', agree, '/', total)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('cmd', choices=['scores'])
    x = a.parse_args()
    assert C.VERSION == 'v2'
    {'scores': scores}[x.cmd]()
