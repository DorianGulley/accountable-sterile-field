#!/usr/bin/env python3
"""Side-by-side table of analyze_baseline.py reports, e.g. the baseline and each arm on the same windows.

  python3 scripts/compare_arms.py baseline=results/a-baseline arm-4=results/a-arm-4 arm-1=results/a-arm-1 \
      arm-1+4=results/a-arm-1+4 --out results/arms-comparison.md

Each argument is LABEL=DIRECTORY, where DIRECTORY holds by_condition.csv and per_class.csv.
Descriptive only: no confidence intervals or significance tests (use paired, session-clustered
methods for those). Standard library only.
"""
import argparse
import csv
import json
from pathlib import Path

SUMMARY = ['violation_recall', 'violation_precision', 'false_alarm_rate', 'class_recall_violators',
           'class_correct_r50', 'invalid_final_rate']
CLASS_RECALL = 'ABCD'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def table(reports):
    rows = []
    for label, folder in reports:
        provenance = json.loads((folder / 'provenance.json').read_text()) if (folder / 'provenance.json').exists() else {}
        recall = {(r['condition'], r['class_label']): r['recall'] for r in read(folder / 'per_class.csv')}
        for r in read(folder / 'by_condition.csv'):
            rows.append(dict(arm=label, condition=r['condition'], windows=provenance.get('windows', ''),
                             **{k: r[k] for k in SUMMARY},
                             **{f'recall_{c}': recall.get((r['condition'], c), '') for c in CLASS_RECALL}))
    return sorted(rows, key=lambda r: (r['condition'], [l for l, _ in reports].index(r['arm'])))


def markdown(rows):
    headers = list(rows[0])

    def cell(header, value):
        if header in ('arm', 'condition', 'windows'):
            return str(value)
        try:
            return f'{float(value):.4f}'
        except (TypeError, ValueError):
            return 'N/A'  # undefined denominator in the source report
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(cell(h, r[h]) for h in headers) + ' |' for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('reports', nargs='+', help='LABEL=DIRECTORY')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    reports = []
    for item in a.reports:
        label, _, folder = item.partition('=')
        if not label or not folder:
            raise SystemExit('Use LABEL=DIRECTORY, e.g. arm-4=results/a-arm-4')
        reports.append((label, Path(folder)))
    rows = table(reports)
    windows = {r['windows'] for r in rows}
    text = markdown(rows)
    if len(windows) > 1:
        text = ('WARNING: the reports cover different numbers of windows; '
                'score every arm with the same --qids-file before comparing.\n\n') + text
    print(text)
    if a.out:
        a.out.write_text(text + '\n')


if __name__ == '__main__':
    main()
