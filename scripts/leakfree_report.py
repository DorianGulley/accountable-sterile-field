"""Write-up metrics: zero-shot Qwen vs Qwen-only layer vs track-feature classifier vs hybrid (v2 benchmark).

Re-scores every system from its saved prediction file with the benchmark scorer (leakfree_score.py, frozen
analyze_baseline formulas) and the paired cluster bootstrap (leakfree_bootstrap.py). Nothing is trained or tuned
here, and no prediction is changed. Two cohorts:

  training  27 sessions, leave-one-session-out predictions (development evidence; designs were chosen here)
  test      18 held-out sessions, frozen designs (each frozen before its test labels were read)

Bootstrap: 2,000 resamples, seed 0, training drawn first then test, which reproduces the ranges in
qwen_layer/dev_report.json and scores/bootstrap_v2_*.json exactly. Test prediction files are checked against the
hashes in their frozen receipts before scoring.

Usage: LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_report.py
Writes RUN/report/{metrics.json, tables.md, per_class.csv, inputs.json}.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402
import leakfree_score as S  # noqa: E402
import leakfree_bootstrap as B  # noqa: E402

N, SEED = 2000, 0
OUT = C.RUN / 'report'
Q = C.RUN / 'qwen_layer'
NAMES = {'zero_shot': 'Zero-shot Qwen (C4)', 'qwen_only': 'Qwen-only layer (logistic regression)',
         'qwen_only_gbm': 'Qwen-only layer (GBM, not frozen)', 'classifier': 'Track-feature classifier (step 3)',
         'hybrid': 'Hybrid: track features + Qwen (GBM)'}
# cohort -> system -> (prediction file, frozen receipt, receipt hash key)
SYSTEMS = {
    'training': {
        'zero_shot': (sorted(Q.glob('out_lp_*.jsonl')), None, None),
        'qwen_only': ([Q / 'qwen_only_logreg_train_loso_predictions.jsonl'], None, None),
        'qwen_only_gbm': ([Q / 'qwen_only_gbm_train_loso_predictions.jsonl'], None, None),
        'classifier': ([C.RUN / 'bcd/base_train_loso_predictions.jsonl'], None, None),
        'hybrid': ([Q / 'hybrid_gbm_train_loso_predictions.jsonl'], None, None),
    },
    'test': {
        'zero_shot': ([C.RUN / 'out_qwen_bf16_v2.jsonl'], C.RUN / 'receipt_v2.json', None),
        'qwen_only': ([Q / 'qwen_only_logreg_test_predictions.jsonl'], Q / 'frozen_receipt_qwen_only_logreg.json', 'test_predictions_sha256'),
        'classifier': ([C.RUN / 'learned/gbm_no_c4__confirmation_predictions_v2.jsonl'], C.RUN / 'learned/frozen_receipt_v2.json',
                       'confirmation_predictions_sha256'),
        'hybrid': ([Q / 'hybrid_gbm_test_predictions.jsonl'], Q / 'frozen_receipt_hybrid_gbm.json', 'test_predictions_sha256'),
    },
}
PAIRS = [('qwen_only', 'zero_shot'), ('classifier', 'zero_shot'), ('hybrid', 'zero_shot'),
         ('hybrid', 'classifier'), ('hybrid', 'qwen_only'), ('classifier', 'qwen_only')]
GATED = [('qwen_only', 'zero_shot'), ('classifier', 'zero_shot'), ('hybrid', 'zero_shot'), ('hybrid', 'classifier')]
METRICS = B.METRICS + ['accuracy']


def load_preds(paths):
    preds = {}
    for p in paths:
        for r in C.readrows(p):
            try:
                preds[r['qid']] = json.loads(r['text']) if isinstance(r['text'], str) else r['text']
            except (json.JSONDecodeError, TypeError):
                preds[r['qid']] = {}
    return preds


def check_receipt(paths, receipt, key):
    if receipt is None:
        return None
    rec = json.loads(receipt.read_text())
    if key is None:
        return dict(receipt=str(receipt.relative_to(C.ROOT)), checked=False)
    ok = rec[key] == C.sha(paths[0])
    if not ok:
        sys.exit(f'{paths[0]} does not match {receipt} ({key}); refusing to report')
    return dict(receipt=str(receipt.relative_to(C.ROOT)), checked=True, threshold=rec.get('threshold'), frozen_at=rec.get('frozen_at'))


def accuracy(M):
    return np.trace(M, axis1=-2, axis2=-1) / M.sum((-1, -2))


def score_cohort(name, qids, tracks, w, intervals, rng):
    sysd = SYSTEMS[name]
    cl = B.clusters(w, qids)
    sub = {q: tracks[q] for q in qids}
    res = dict(sessions=sorted({w[q]['session'] for q in qids}), windows=len(qids), systems={}, paired={}, gates={})
    people, conf = {}, {}
    for s, (paths, receipt, key) in sysd.items():
        rc = check_receipt(paths, receipt, key)
        preds = load_preds(paths)
        missing = sum(q not in preds for q in qids)
        recs, unmatched = S.gold_records({q: preds.get(q, {}) for q in qids}, sub, w)
        m = S.metrics(recs, w, intervals, qids)
        people[s] = B.people_records(recs, w, intervals, qids)
        conf[s] = B.counts(people[s], cl)
        pc = {c: dict(support=sum(r['gold'] == c for r in people[s]), predicted=sum(r['prediction'] == c for r in people[s]),
                      correct=sum(r['gold'] == c and r['prediction'] == c for r in people[s]),
                      precision=m['classes'][c]['precision'], recall=m['classes'][c]['recall'], f1=m['classes'][c]['f1'] or 0.0)
              for c in 'ABCDE'}
        sm = m['summary']
        res['systems'][s] = dict(label=NAMES[s], files=[str(p.relative_to(C.ROOT)) for p in paths], receipt=rc, windows_missing=missing,
                                 summary=dict(macro_f1_ABCD=sm['macro_f1_ABCD'], violation_precision=sm['violation_precision'],
                                              violation_recall=sm['violation_recall'], violation_f1=sm['violation_f1'],
                                              false_alarm_rate=sm['false_alarm_rate'], accuracy=sm['accuracy'], people=sm['people']),
                                 classes=pc, breach_predictions_on_unmatched_tracks=dict(sorted(unmatched.items())))
    k = next(iter(conf.values())).shape[0]
    draws = rng.integers(0, k, size=(N, k))
    boot, point = {}, {}
    for s, M in conf.items():
        Mb = M[draws].sum(1)
        boot[s] = dict(B.metric_vec(Mb), accuracy=accuracy(Mb))
        point[s] = dict(B.metric_vec(M.sum(0)), accuracy=accuracy(M.sum(0)))
        res['systems'][s]['ci95'] = {mt: [float(np.percentile(boot[s][mt], 2.5)), float(np.percentile(boot[s][mt], 97.5))] for mt in METRICS}
    support = dict(zip(B.LABELS, next(iter(conf.values())).sum((0, 2)).astype(int).tolist()))
    res['support'], res['clusters'] = support, k
    for a, b in PAIRS:
        d = {mt: boot[a][mt] - boot[b][mt] for mt in METRICS}
        res['paired'][f'{a} - {b}'] = {mt: dict(point=float(point[a][mt] - point[b][mt]), lo=float(np.percentile(d[mt], 2.5)),
                                               hi=float(np.percentile(d[mt], 97.5)), p_gt0=float((d[mt] > 0).mean())) for mt in METRICS}
    if name == 'test':
        for a, b in GATED:
            res['gates'][f'{a} vs {b}'] = B.gate(res['paired'][f'{a} - {b}'], people[b], people[a], support)
    return res


def pct(x):
    return '—' if x is None else f'{100 * x:.1f}'


def tables(rep):
    L = ['# Leak-free v2: Qwen-only vs classifier vs hybrid', '',
         f'Generated by `scripts/leakfree_report.py` (bootstrap {N} resamples, seed {SEED}). F1, precision, recall and rates in %.',
         'Counts are people correctly classified / gold people of that class (predicted in parentheses).', '']
    for coh, r in rep['cohorts'].items():
        head = {'training': 'Training sessions, leave-one-session-out (development evidence; designs were selected here)',
                'test': 'Held-out test sessions, frozen designs (test used twice: step 3 first, then the two Qwen layers)'}[coh]
        L += [f'## {head}', '', f"{len(r['sessions'])} sessions, {r['windows']} windows, {r['clusters']} clusters. "
              f"Support: " + ', '.join(f'{c} {r["support"][c]}' for c in 'ABCDE') + '.', '',
              '| system | macro A–D F1 [95% CI] | A F1 | B | C | D | violation F1 | false alarms | accuracy |', '|---|---|---|---|---|---|---|---|---|']
        for s, v in r['systems'].items():
            sm, ci, pc = v['summary'], v['ci95'], v['classes']
            L.append(f"| {v['label']} | {pct(sm['macro_f1_ABCD'])} [{pct(ci['macro_ABCD'][0])}, {pct(ci['macro_ABCD'][1])}] | {pct(pc['A']['f1'])} | "
                     + ' | '.join(f"{pc[c]['correct']}/{pc[c]['support']} ({pc[c]['predicted']})" for c in 'BCD')
                     + f" | {pct(sm['violation_f1'])} | {pct(sm['false_alarm_rate'])} | {pct(sm['accuracy'])} |")
        L += ['', '**Paired differences** (first minus second; point [95% CI], F1 points):', '',
              '| comparison | macro A–D | A | B | C | D | violation F1 | false alarms |', '|---|---|---|---|---|---|---|---|']
        for k, d in r['paired'].items():
            L.append(f'| {k} | ' + ' | '.join(f"{100 * d[m]['point']:+.1f} [{100 * d[m]['lo']:+.1f}, {100 * d[m]['hi']:+.1f}]"
                                              for m in ['macro_ABCD', 'A', 'B', 'C', 'D', 'violation_f1', 'false_alarm']) + ' |')
        if r['gates']:
            L += ['', '**Agreed success gate** (all checks must pass):', '', '| comparison | passed | failed checks | McNemar fixed/broken |', '|---|---|---|---|']
            for k, g in r['gates'].items():
                failed = [c for c, ok in g['checks'].items() if not ok]
                L.append(f"| {k} | {'yes' if g['passed'] else 'no'} | {'; '.join(failed) or '—'} | {g['mcnemar']['fixed']}/{g['mcnemar']['broken']} |")
        L.append('')
    L += ['## Per-class precision / recall / F1', '', '| cohort | system | class | support | predicted | correct | precision | recall | F1 |',
          '|---|---|---|---|---|---|---|---|---|']
    for coh, r in rep['cohorts'].items():
        for s, v in r['systems'].items():
            for c in 'ABCD':
                x = v['classes'][c]
                L.append(f"| {coh} | {s} | {c} | {x['support']} | {x['predicted']} | {x['correct']} | {pct(x['precision'])} | {pct(x['recall'])} | {pct(x['f1'])} |")
    qr = rep.get('qwen_run')
    cs = rep.get('consistency')
    if cs:
        L += ['', f"Consistency: the test-cohort paired ranges match the earlier per-step bootstrap reports "
              f"({len(cs['comparisons'])} comparisons; largest absolute difference {cs['max_abs_difference']:.1e})."]
    if qr:
        L += ['', '## Qwen logprob run checks (`qwen_layer/features_report.json`)', '',
              f"People with class probabilities: {qr['people_with_class_probs']}/{qr['people']}; with all four probes: "
              f"{qr['people_with_all_probes']}/{qr['people']}; valid probe answers: {qr['probe_valid']}/{qr['probe_calls']}; "
              f"C4 text identical to the earlier zero-shot runs: {qr['identical_text']}/{qr['compared_to_zero_shot']} windows "
              f"({qr['identical_parsed']} identical after parsing).", '']
    return '\n'.join(L) + '\n'


OLD = {'zero_shot': 'leakfree_C4', 'classifier': 'step3_gbm', 'qwen_only': 'qwen_only_logreg', 'hybrid': 'hybrid_gbm'}


def consistency(rep):
    """Compare test-cohort paired ranges with the earlier per-step bootstrap reports (same seed and draws)."""
    out, worst = {}, 0.0
    for f in ['bootstrap_v2_test.json', 'bootstrap_v2_qwen_only.json', 'bootstrap_v2_hybrid_vs_step3.json']:
        p = C.RUN / 'scores' / f
        if not p.exists():
            continue
        old = json.loads(p.read_text())['confirmation']['paired']
        for a, b in PAIRS:
            k = f'{OLD[a]} - {OLD[b]}'
            if k in old:
                new = rep['cohorts']['test']['paired'][f'{a} - {b}']
                dmax = max(abs(new[m][x] - old[k][m][x]) for m in B.METRICS for x in ('point', 'lo', 'hi'))
                out[f'{f}: {k}'] = dmax
                worst = max(worst, dmax)
    print(f'consistency with earlier bootstrap reports: {len(out)} comparisons, max abs difference {worst:.2e}')
    return dict(max_abs_difference=worst, comparisons=out)


def main():
    if C.VERSION != 'v2':
        sys.exit('run with LEAKFREE_VERSION=v2')
    tracks, w, intervals = S.load()
    co = S.cohorts(tracks)
    rng = np.random.default_rng(SEED)
    rep = dict(version='v2', bootstrap=dict(n=N, seed=SEED, unit='overlapping-window cluster within session', interval='percentile 95%'),
               cohorts={})
    rep['cohorts']['training'] = score_cohort('training', co['development'], tracks, w, intervals, rng)  # drawn first (matches dev())
    rep['cohorts']['test'] = score_cohort('test', co['confirmation'], tracks, w, intervals, rng)
    rep['consistency'] = consistency(rep)
    fr = Q / 'features_report.json'
    if fr.exists():
        rep['qwen_run'] = json.loads(fr.read_text())
    OUT.mkdir(exist_ok=True)
    (OUT / 'metrics.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    (OUT / 'tables.md').write_text(tables(rep))
    with open(OUT / 'per_class.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['cohort', 'system', 'class', 'support', 'predicted', 'correct', 'precision', 'recall', 'f1'])
        for coh, r in rep['cohorts'].items():
            for s, v in r['systems'].items():
                for c in 'ABCDE':
                    x = v['classes'][c]
                    wr.writerow([coh, s, c, x['support'], x['predicted'], x['correct'], x['precision'], x['recall'], x['f1']])
    files = sorted({p for coh in SYSTEMS.values() for paths, rc, _ in coh.values() for p in paths + ([rc] if rc else [])}
                   | {C.TRACKS, Path(__file__), Path(S.__file__), Path(B.__file__)})
    (OUT / 'inputs.json').write_text(json.dumps({str(p.relative_to(C.ROOT)): C.sha(p) for p in files}, indent=1) + '\n')
    print((OUT / 'tables.md').read_text())


if __name__ == '__main__':
    main()
