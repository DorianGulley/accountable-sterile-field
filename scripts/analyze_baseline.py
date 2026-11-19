#!/usr/bin/env python3
"""Essential descriptive evaluation of the sterile-field benchmark.

Reads local JSONL and a trusted course-kit tarball; never executes kit scripts.
Pandas/numpy are needed only to deserialize the kit's ground-truth pickle.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import statistics
import tarfile

CLASSES = 'ABCDE'
CONDITIONS = ('C0', 'C1', 'C2', 'C3', 'C4', 'C4g')
CONDITION_DESCRIPTIONS = {
    'C0': 'Frames and person IDs',
    'C1': 'Frames + phase',
    'C2': 'Frames + phase + sterility',
    'C3': 'Frames + phase + zones',
    'C4': 'Frames + phase + zones + commentary',
    'C4g': 'Frames + phase + zones + guidelines',
}
LABELS = dict(zip(CLASSES, ('Back turning', 'Boundary encroachment', 'Zone crossing',
                          'Front-to-back pass', 'No violation')))


def ratio(a, b):
    return a / b if b else None


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def parse_answer(text, ids, duration):
    """Extract first JSON object, but track strict JSON-only compliance separately."""
    issues = []
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                issues.append('duplicate_key')
            d[k] = v
        return d
    try:
        start = text.index('{')
        obj, end = json.JSONDecoder(object_pairs_hook=pairs).raw_decode(text[start:])
    except (ValueError, TypeError, AttributeError):
        return {}, ['parse_failure'], False
    strict = not text[:start].strip() and not text[start + end:].strip()
    if not strict:
        issues.append('extra_text')
    if set(obj) != set(ids):
        issues.append('person_ids')
    predictions = {}
    for person in ids:
        value = obj.get(person)
        if (not isinstance(value, dict) or not isinstance(value.get('class'), str)
                or value['class'] not in list(CLASSES)):
            issues.append('missing_or_invalid_class')
            continue
        cls = value['class']
        a, b = value.get('start_s'), value.get('end_s')
        number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        valid_time = ((a is None and b is None) if cls == 'E' else
                      (number(a) and number(b) and 0 <= a < b <= duration))
        if set(value) != {'class', 'start_s', 'end_s'}:
            issues.append('schema_fields')
        if not valid_time:
            issues.append('invalid_time')
        predictions[person] = (cls, (a, b) if valid_time and cls != 'E' else None)
    return predictions, sorted(set(issues)), strict


def tiou(interval, gold):
    if interval is None:
        return 0.0
    merged = []
    for a, b in sorted(gold):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    a, b = interval
    inter = sum(max(0, min(b, y) - max(a, x)) for x, y in merged)
    union = b - a + sum(y - x for x, y in merged) - inter
    return inter / union if union else 0.0


def evaluate(records, windows, intervals, conditions):
    seen, people, units, failures = set(), [], [], []
    for r in records:
        qid, cond = r['qid'], r['cond']
        if qid not in windows or cond not in conditions:
            raise ValueError(f'Unexpected window/condition: {qid}|{cond}')
        if (qid, cond) in seen:
            raise ValueError(f'Duplicate result: {qid}|{cond}')
        seen.add((qid, cond))
        if r.get('custom_id', f'{qid}|{cond}') != f'{qid}|{cond}':
            raise ValueError(f'Inconsistent custom_id: {r.get("custom_id")}')
    # Include missing units in denominators, rather than silently dropping them.
    lookup = {(r['qid'], r['cond']): r for r in records}
    for qid, w in windows.items():
        for cond in conditions:
            r = lookup.get((qid, cond))
            issues = []
            pred = {}
            if r is None:
                issues = ['missing_result']
            elif 'error' in r:
                issues = ['request_error']
            else:
                if r.get('W', w['W']) != w['W']:
                    raise ValueError(f'Duration mismatch: {qid}|{cond}')
                pred, issues, _ = parse_answer(r.get('text', ''), w['ids'], w['W'])
                if r.get('finish') == 'length':
                    issues.append('truncated')
            intermediate = bool(r and r.get('invalid_parts'))
            unit = dict(qid=qid, condition=cond, duration_s=w['W'], received=r is not None,
                        invalid=bool(issues), invalid_intermediate=intermediate,
                        retried=bool(r and r.get('retried')), correct=True)
            units.append(unit)
            for issue in issues:
                failures.append(dict(qid=qid, condition=cond, person='', gold='', prediction='', reason=issue))
            if intermediate:
                failures.append(dict(qid=qid, condition=cond, person='', gold='', prediction='', reason='invalid_intermediate'))
            for p in w['ids']:
                gold = w['gold'][p]
                cls, interval = pred.get(p, ('INVALID', None))
                correct = cls == gold
                unit['correct'] &= correct
                overlap = tiou(interval, intervals[qid][p]) if gold != 'E' and correct else 0.0
                people.append(dict(qid=qid, condition=cond, duration_s=w['W'], person=p,
                                   gold=gold, prediction=cls, correct=correct, tiou=overlap))
                reason = None
                if cls == 'INVALID': reason = 'unscorable_class'
                elif gold != 'E' and cls == 'E': reason = 'missed_violation'
                elif gold == 'E' and cls != 'E': reason = 'false_alarm'
                elif not correct: reason = 'wrong_violation_class'
                elif gold != 'E' and overlap < .5: reason = 'correct_class_low_tiou'
                if reason:
                    failures.append(dict(qid=qid, condition=cond, person=p, gold=gold, prediction=cls, reason=reason))
    return people, units, failures


def class_metrics(rows, cls):
    support = sum(r['gold'] == cls for r in rows)
    predicted = sum(r['prediction'] == cls for r in rows)
    tp = sum(r['gold'] == cls and r['prediction'] == cls for r in rows)
    return dict(support=support, precision=ratio(tp, predicted), recall=ratio(tp, support),
                f1=ratio(2 * tp, support + predicted))


def summary(rows, units):
    positive = [r for r in rows if r['gold'] != 'E']
    negative = [r for r in rows if r['gold'] == 'E']
    tp = sum(r['prediction'] in 'ABCD' for r in positive)
    fp = sum(r['prediction'] in 'ABCD' for r in negative)
    return dict(expected_units=len(units), received_units=sum(u['received'] for u in units),
                people=len(rows), gold_violators=len(positive), gold_nonviolators=len(negative),
                invalid_final_units=sum(u['invalid'] for u in units), invalid_final_rate=mean([u['invalid'] for u in units]),
                invalid_intermediate_units=sum(u['invalid_intermediate'] for u in units),
                retried_units=sum(u['retried'] for u in units),
                accuracy=mean([r['correct'] for r in rows]),
                macro_f1=mean([class_metrics(rows, c)['f1'] for c in CLASSES]),
                violation_precision=ratio(tp, tp + fp), violation_recall=ratio(tp, len(positive)),
                violation_f1=ratio(2 * tp, len(positive) + tp + fp),
                false_alarm_rate=ratio(fp, len(negative)),
                invalid_class_rate=mean([r['prediction'] == 'INVALID' for r in rows]),
                class_recall_violators=mean([r['correct'] for r in positive]),
                class_correct_r50=mean([r['correct'] and r['tiou'] >= .5 for r in positive]),
                mean_tiou_class_correct=mean([r['tiou'] for r in positive if r['correct']]),
                all_people_correct=mean([u['correct'] for u in units]))


def save_table(out, name, rows, headers=None):
    headers = list(headers or rows[0])
    if 'condition' in headers:
        headers.insert(headers.index('condition') + 1, 'condition_description')
        rows = [dict(row, condition_description=CONDITION_DESCRIPTIONS[row['condition']])
                for row in rows]
    with (out / f'{name}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader(); writer.writerows(rows)
    def cell(v):
        if v is None: return 'N/A'
        if isinstance(v, float): return f'{v:.4f}'
        return str(v).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(cell(r[h]) for h in headers) + ' |' for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True, help='Local out_qwen_bf16.jsonl')
    parser.add_argument('--kit', type=Path, required=True, help='Trusted course student_kit_v2.tgz (contains a pickle)')
    parser.add_argument('--out', type=Path, required=True, help='Report directory')
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument('--qids-file', type=Path,
                        help='Optional JSON list of qids (or a selection.json) that defines the expected windows; '
                             'use the same file for every arm and the baseline so they are scored on identical windows')
    args = parser.parse_args()
    with tarfile.open(args.kit) as archive:
        members = {m.name.removeprefix('./'): m for m in archive.getmembers()}
        windows = pickle.load(archive.extractfile(members['data/inputs_full_min0.4.pkl']))
        intervals = json.load(archive.extractfile(members['data/gold_intervals_full.json']))
    records = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    if any(r['cond'] not in CONDITIONS for r in records):
        raise ValueError('Results contain an unknown condition')
    records = [r for r in records if r['cond'] in args.conditions]
    if args.qids_file:
        scope = [x['qid'] if isinstance(x, dict) else x for x in json.loads(args.qids_file.read_text())]
        if not scope or set(scope) - set(windows):
            raise ValueError('--qids-file is empty or lists windows that are not in the kit')
        windows = {q: windows[q] for q in scope}
        # Results outside the scope (e.g. a full baseline scored on a test split) are not part of this report.
        records = [r for r in records if r['qid'] in windows]
    people, units, failures = evaluate(records, windows, intervals, args.conditions)
    args.out.mkdir(parents=True, exist_ok=True)
    sections = []
    summaries = [dict(condition=c, **summary(
        [r for r in people if r['condition'] == c],
        [u for u in units if u['condition'] == c])) for c in args.conditions]
    save_table(args.out, 'by_condition', summaries)
    dimensions = {
        'response_validity': ['condition', 'expected_units', 'received_units', 'invalid_final_units', 'invalid_final_rate',
                              'invalid_intermediate_units', 'retried_units'],
        'detection': ['condition', 'gold_violators', 'gold_nonviolators', 'violation_precision', 'violation_recall', 'violation_f1',
                      'false_alarm_rate', 'invalid_class_rate'],
        'classification': ['condition', 'accuracy', 'macro_f1', 'class_recall_violators',
                           'all_people_correct'],
        'timing': ['condition', 'class_correct_r50', 'mean_tiou_class_correct'],
    }
    for name, columns in dimensions.items():
        table = [{key: row[key] for key in columns} for row in summaries]
        sections.append(f'## {name}\n\n' + save_table(args.out, name, table))
    table = []
    for c in args.conditions:
        for d in sorted({w['W'] for w in windows.values()}):
            metrics = summary([r for r in people if r['condition'] == c and r['duration_s'] == d],
                              [u for u in units if u['condition'] == c and u['duration_s'] == d])
            table.append(dict(condition=c, duration_s=d, **{k: metrics[k] for k in
                ['expected_units', 'invalid_final_rate', 'violation_recall', 'false_alarm_rate', 'class_correct_r50']}))
    sections.append('## by_condition_duration\n\n' + save_table(args.out, 'by_condition_duration', table))
    per_class, confusion = [], []
    for c in args.conditions:
        subset = [r for r in people if r['condition'] == c]
        counts = collections.Counter((r['gold'], r['prediction']) for r in subset)
        for cls in CLASSES:
            per_class.append(dict(condition=c, class_label=cls, behavior=LABELS[cls], **class_metrics(subset, cls)))
            confusion.append(dict(condition=c, gold=cls, **{p: counts[cls, p] for p in [*CLASSES, 'INVALID']}))
    sections.append('## per_class\n\n' + save_table(args.out, 'per_class', per_class))
    sections.append('## confusion_matrix\n\n' + save_table(args.out, 'confusion_matrix', confusion))
    counts = collections.Counter((f['condition'], f['reason']) for f in failures)
    reasons = sorted({f['reason'] for f in failures})
    table = [dict(reason=reason, **{c: counts[c, reason] for c in args.conditions}) for reason in reasons]
    if not table:
        table = [dict(reason='none', **{c: 0 for c in args.conditions})]
    sections.append('## failure_counts\n\n' + save_table(args.out, 'failure_counts', table))
    save_table(args.out, 'failure_cases', failures,
               ['qid', 'condition', 'person', 'gold', 'prediction', 'reason'])
    notes = '''# Essential baseline analysis

All rates are fractions (0–1); N/A means an undefined denominator. Descriptive results only; no confidence intervals or significance tests.

- Expected scope is every window in the kit × selected conditions. Missing results count as invalid and incorrect. Duplicate/unexpected units stop analysis.
- Predictions are per labeled person per window. Repeated conditions and overlapping windows are not independent samples.
- First JSON object is extracted; surrounding text, duplicate keys, schema violations and invalid times are flagged. Valid class labels are retained despite timing errors. Unavailable labels are INVALID, never E.
- Binary detection: A–D versus E. A wrong violation type still counts as detected. INVALID reduces recall on gold violations, is excluded from positive predictions, and is separately reported in invalid_class_rate; false_alarm_rate alone does not measure invalid outputs.
- Per-class recall = correct / gold support; precision = correct / predicted support. F1 is zero for a supported class with no predictions. Macro-F1 averages defined A–E F1 scores.
- class_correct_r50: correct class AND temporal IoU >= 0.5, divided by ALL gold violating people. Invalid times score zero. mean_tiou_class_correct is conditional on correct violation class; invalid times remain zero. Gold intervals are merged before IoU.
- all_people_correct measures class correctness for all people in a window, not timing/schema correctness.
- invalid_intermediate_units uses the runner's invalid_parts field (may include the last chunk); it is not a revalidation of each chunk. Counts are affected units, not failed attempts. retried_units does not measure retry recovery because initial attempts may not be saved.
- Failure counts mix unit-level format/pipeline issues and person-level prediction failures; reasons overlap. failure_cases.csv provides identifiers for review. No causal failure labels are inferred without inspecting frames.
- C0=frames/boxes; C1=phase; C2=sterility; C3=zone context; C4=commentary; C4g=length-matched guidelines. See the course prompts for exact composition.
'''
    provenance = dict(results=str(args.results.resolve()), kit=str(args.kit.resolve()),
                      results_sha256=hashlib.sha256(args.results.read_bytes()).hexdigest(),
                      kit_sha256=hashlib.sha256(args.kit.read_bytes()).hexdigest(), conditions=args.conditions,
                      qids_file=str(args.qids_file.resolve()) if args.qids_file else None, windows=len(windows))
    (args.out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    report = notes + '\n\n' + '\n\n'.join(sections) + '\n'
    (args.out / 'report.md').write_text(report)
    print(report)
    print(f'\nSaved report and CSV tables to {args.out.resolve()}')


if __name__ == '__main__':
    main()
