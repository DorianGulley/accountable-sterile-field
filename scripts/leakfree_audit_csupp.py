"""Leak audit of the frozen C supplement (temporal-actor-contact-full-001). Diagnostic only; nothing is tuned.

The supplement queried a person on a frame only if the kit had a box for them there (any source,
including the label-leaking src='gt' boxes) and the kit zone line said unsterile. This script:
  1. counts queried person-frames by gold class and box source;
  2. re-applies the supplement's own frozen rule (analysis_worker.contact_spans, verification guard,
     merged fields, torso arm) with observations on gt-box frames removed, i.e. what it would have
     found from ordinary tracker boxes alone (kit zone lines are still used, so this is an upper bound
     on a fully leak-free version);
  3. scores both with the frozen analyze_baseline on the full dataset and on the leak-free benchmark's
     development/confirmation windows.
Writes notebooks/qwen_benchmark_runs/leakfree-benchmark-001/audit_c_supplement.json
"""
import collections
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'notebooks/qwen_benchmark_runs/temporal-actor-contact-full-001'
OUT = ROOT / 'notebooks/qwen_benchmark_runs/leakfree-benchmark-001/audit_c_supplement.json'
sys.path.insert(0, str(D))
sys.path.insert(0, str(ROOT / 'scripts'))
import analysis_worker as AW  # noqa: E402
import analyze_baseline as A  # noqa: E402
import leakfree_common as C  # noqa: E402


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    W = pickle.load(open(D / 'kit/data/inputs_full_min0.4.pkl', 'rb'))
    intervals = json.load(open(D / 'kit/data/gold_intervals_full.json'))
    manifest = json.load(open(D / 'focused_manifest.json'))
    ev = [r for r in rows(D / 'results/actor_contact_evidence.jsonl') if r['arm'] == 'torso']

    def src(r):
        w = W[r['qid']]
        b = w['boxes']
        hit = b[(b.frame_index == w['s0'] + r['n']) & (b.P == r['person'])]
        return hit.iloc[0].src if len(hit) else None

    for r in ev:
        r['_src'] = src(r)
    by_class = collections.defaultdict(collections.Counter)
    for r in ev:
        by_class[W[r['qid']]['gold'][r['person']]][r['_src']] += 1

    baseline = {r['qid']: r for r in rows(D / 'baseline_c4.jsonl') if r['cond'] == 'C4'}
    by_q = collections.defaultdict(list)
    for r in ev:
        by_q[r['qid']].append(r)

    def predictions(keep):
        out = []
        for m in manifest:
            spans = AW.contact_spans([r for r in by_q[m['qid']] if keep(r)], m, verification=True, merge_fields=True)
            obj = json.loads(baseline[m['qid']]['text'])
            for p, e in spans.items():
                if obj.get(p, {}).get('class') == 'E':
                    obj[p] = {k: e[k] for k in ('class', 'start_s', 'end_s')}
            out.append(dict(baseline[m['qid']], text=json.dumps(obj)))
        return out

    arms = {'baseline_C4': list(baseline.values()),
            'C_supplement_as_run': predictions(lambda r: True),
            'C_supplement_tracker_boxes_only': predictions(lambda r: r['_src'] != 'gt')}
    lf = set(json.loads((C.RUN / 'tracks.json').read_text())['windows'][i]['qid'] for i in range(645))
    tracks = {t['qid']: t['cohort'] for t in json.loads((C.RUN / 'tracks.json').read_text())['windows']}
    scopes = {'full_dataset': set(W), 'leakfree_development': {q for q, c in tracks.items() if c == 'development'},
              'leakfree_confirmation': {q for q, c in tracks.items() if c == 'confirmation'}}
    assert lf == set(tracks)
    rep = dict(queried_person_frames_by_gold_and_box_source={g: dict(c) for g, c in by_class.items()}, scores={})
    for name, preds in arms.items():
        rep['scores'][name] = {}
        for sc, qs in scopes.items():
            people, units, _ = A.evaluate([r for r in preds if r['qid'] in qs], {q: W[q] for q in sorted(qs)}, intervals, ['C4'])
            cm = A.class_metrics(people, 'C')
            s = A.summary(people, units)
            rep['scores'][name][sc] = dict(accuracy=s['accuracy'], C_tp=round((cm['recall'] or 0) * cm['support']), C_support=cm['support'],
                                           C_predicted=sum(p['prediction'] == 'C' for p in people), C_f1=cm['f1'],
                                           macro_f1_ABCD=sum((A.class_metrics(people, c)['f1'] or 0) for c in 'ABCD') / 4)
    OUT.write_text(json.dumps(rep, indent=1) + '\n')
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
