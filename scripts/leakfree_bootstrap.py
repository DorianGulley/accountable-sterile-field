"""Confidence intervals for the leak-free benchmark (cluster bootstrap, paired across systems).

Unit of resampling: a *cluster* = windows of one session whose frame spans overlap (the 3/8/32 s
windows around the same moment share people and events, so they are not independent). Clusters are
resampled with replacement within each cohort; every system is scored on the same resample, so
differences are paired. Metrics use the frozen analyze_baseline formulas (F1 = 2TP/(support+predicted),
undefined -> 0 as in macro F1).

Usage: leakfree_bootstrap.py [--n 2000] [--extra NAME=PRED.jsonl ...]
Writes RUN/scores/bootstrap.json and prints a table.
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

LABELS = 'ABCDE'
METRICS = ['A', 'B', 'C', 'D', 'macro_ABCD', 'violation_f1', 'false_alarm']


def people_records(records, w, intervals, qids):
    people, _, _ = S.A.evaluate([r for r in records if r['qid'] in qids], {q: w[q] for q in sorted(qids)}, intervals, ['C4'])
    return people


def systems(extra):
    tracks, w, intervals = S.load()
    p = json.loads((C.KIT.parent / 'protocol.json').read_text())
    recs = {
        'kit_C4_leaky': [r for r in C.readrows(p['reference_predictions']) if r['cond'] == 'C4' and r['qid'] in tracks],
        'kit_C4+Csupp_leaky': [r for r in C.readrows(p['starting_predictions']) if r['cond'] == 'C4' and r['qid'] in tracks],
    }
    for name, path in [('leakfree_C4', C.RUN / ('out_qwen_bf16_v2.jsonl' if C.VERSION == 'v2' else 'out_qwen_bf16.jsonl'))] + extra:
        preds = {}
        for r in C.readrows(Path(path)):
            try:
                preds[r['qid']] = json.loads(r['text']) if isinstance(r['text'], str) else r['text']
            except (json.JSONDecodeError, TypeError):
                preds[r['qid']] = {}
        recs[name] = S.gold_records(preds, tracks, w)[0]
    return tracks, w, intervals, recs


def clusters(w, qids):
    by_s = collections.defaultdict(list)
    for q in qids:
        by_s[w[q]['session']].append((w[q]['s0'], w[q]['s0'] + w[q]['N'], q))
    out = {}
    for s, spans in by_s.items():
        spans.sort()
        cid, end = None, -1
        for a, b, q in spans:
            if a >= end:
                cid = f'{s}:{a}'
            end = max(end, b)
            out[q] = cid
    return out


def counts(people, cl):
    """Per-cluster confusion counts: array [cluster, gold(5), pred(5)]."""
    ids = sorted(set(cl.values()))
    ix = {c: i for i, c in enumerate(ids)}
    m = np.zeros((len(ids), 5, 5))
    for r in people:
        pr = r['prediction'] if r['prediction'] in LABELS else 'E'
        m[ix[cl[r['qid']]], LABELS.index(r['gold']), LABELS.index(pr)] += 1
    return m


def metric_vec(M):
    """M: [..., 5, 5] confusion (gold x pred) -> dict of metric arrays."""
    sup, pred, tp = M.sum(-1), M.sum(-2), np.diagonal(M, axis1=-2, axis2=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(sup + pred > 0, 2 * tp / (sup + pred), 0.0)
        pos, neg = M[..., :4, :].sum((-1, -2)), M[..., 4, :].sum(-1)
        vtp = M[..., :4, :4].sum((-1, -2))
        vfp = M[..., 4, :4].sum(-1)
        vf1 = np.where(pos + vtp + vfp > 0, 2 * vtp / (pos + vtp + vfp), 0.0)
        fa = np.where(neg > 0, vfp / neg, 0.0)
    out = {c: f1[..., i] for i, c in enumerate('ABCD')}
    out['macro_ABCD'] = f1[..., :4].mean(-1)
    out['violation_f1'], out['false_alarm'] = vf1, fa
    return out


CLASS_MARGIN, FA_MARGIN, SMALL = 0.05, 0.02, 10  # agreed 2026-11-26 (docs/leakfree_benchmark.md, Success criteria)


def gate(paired, base_people, new_people, support):
    """Agreed success criteria for one cohort. paired: this system's paired-difference dict."""
    from scipy.stats import binomtest
    key = lambda r: (r['qid'], r['person'])  # noqa: E731
    b = {key(r): r for r in base_people}
    pairs = [(b[key(r)], r) for r in new_people]
    checks = {'main_macro_gain_ci_above_0': paired['macro_ABCD']['lo'] > 0}
    for c in 'ABCD':
        if support[c] >= SMALL:
            checks[f'class_{c}_no_clear_harm(ci_hi>-{CLASS_MARGIN})'] = paired[c]['hi'] > -CLASS_MARGIN
        else:
            lost = sum(o['gold'] == c and o['prediction'] == c and n['prediction'] != c for o, n in pairs)
            gained = sum(o['gold'] == c and o['prediction'] != c and n['prediction'] == c for o, n in pairs)
            checks[f'class_{c}_net_loss<=1 (lost {lost}, gained {gained})'] = lost - gained <= 1
    checks[f'false_alarm_no_clear_harm(ci_lo<+{FA_MARGIN})'] = paired['false_alarm']['lo'] < FA_MARGIN
    fixed = sum((not o['correct']) and n['correct'] for o, n in pairs)
    broken = sum(o['correct'] and not n['correct'] for o, n in pairs)
    report = dict(checks=checks, passed=all(checks.values()),
                  every_class_improved=all(paired[c]['point'] > 0 for c in 'ABCD' if support[c]),
                  mcnemar=dict(fixed=fixed, broken=broken,
                               p_two_sided=float(binomtest(fixed, fixed + broken, .5).pvalue) if fixed + broken else None))
    return report


def run(n, extra, seed=0, gate_name=None, base='leakfree_C4'):
    tracks, w, intervals, recs = systems(extra)
    rng = np.random.default_rng(seed)
    rep = {}
    for coh, qids in S.cohorts(tracks).items():
        cl = clusters(w, qids)
        people = {k: people_records(v, w, intervals, qids) for k, v in recs.items()}
        conf = {k: counts(p, cl) for k, p in people.items()}
        k = next(iter(conf.values())).shape[0]
        draws = rng.integers(0, k, size=(n, k))
        boot = {name: metric_vec(m[draws].sum(1)) for name, m in conf.items()}
        point = {name: metric_vec(m.sum(0)) for name, m in conf.items()}
        support = next(iter(conf.values())).sum((0, 2))
        r = dict(clusters=k, windows=len(qids), support=dict(zip(LABELS, support.astype(int).tolist())), systems={}, paired={})
        for name in conf:
            r['systems'][name] = {mt: dict(point=float(point[name][mt]), lo=float(np.percentile(boot[name][mt], 2.5)),
                                           hi=float(np.percentile(boot[name][mt], 97.5))) for mt in METRICS}
        for name in conf:
            if name == base:
                continue
            r['paired'][f'{name} - {base}'] = {}
            for mt in METRICS:
                d = boot[name][mt] - boot[base][mt]
                r['paired'][f'{name} - {base}'][mt] = dict(point=float(point[name][mt] - point[base][mt]),
                                                           lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                                                           p_gt0=float((d > 0).mean()))
        if gate_name:
            r['gate'] = gate(r['paired'][f'{gate_name} - {base}'], people[base], people[gate_name], r['support'])
        rep[coh] = r
    return rep


def show(rep):
    f = lambda v: f'{100 * v:5.1f}'  # noqa: E731
    for coh, r in rep.items():
        print(f"\n{coh}: {r['windows']} windows in {r['clusters']} clusters; support {r['support']}")
        for name, s in r['systems'].items():
            print(f'  {name:<20}' + '  '.join(f"{mt} {f(s[mt]['point'])} [{f(s[mt]['lo'])},{f(s[mt]['hi'])}]" for mt in ('macro_ABCD', 'violation_f1', 'A')))
        for name, s in r['paired'].items():
            print(f'  {name:<34}' + '  '.join(f"{mt} {f(s[mt]['point'])} [{f(s[mt]['lo'])},{f(s[mt]['hi'])}]" for mt in ('macro_ABCD', 'violation_f1')))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--n', type=int, default=2000)
    a.add_argument('--extra', nargs='*', default=[])
    a.add_argument('--out', default='bootstrap.json')
    a.add_argument('--gate', default=None, help='apply the agreed success criteria to this --extra system')
    a.add_argument('--base', default='leakfree_C4', help='reference system for paired differences and the gate')
    x = a.parse_args()
    extra = [tuple(e.split('=', 1)) for e in x.extra]
    rep = run(x.n, extra, gate_name=x.gate, base=x.base)
    rep['method'] = dict(n=x.n, seed=0, unit='overlapping-window cluster within session', interval='percentile 95%', base=x.base)
    (C.RUN / 'scores' / x.out).write_text(json.dumps(rep, indent=1) + '\n')
    show({k: v for k, v in rep.items() if k != 'method'})
    for coh in ('development', 'confirmation'):
        if 'gate' in rep[coh]:
            print(f'\n{coh} gate:', json.dumps(rep[coh]['gate'], indent=1))
