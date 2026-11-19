#!/usr/bin/env python3
"""Turn the kit's built requests into request files for the improvement arms.

  python3 make_arms.py --requests pkg/requests_qwen_run.jsonl --out arms --arms 4 1 1+4 --conditions C3 C4

Writes to --out:
  requests_arm-4.jsonl   kit unit format; run it with the kit's vm/run_units.py
  extract_units.jsonl    one context-free extraction unit per window (shared by arms 1 and 1+4)
  decision_plans.jsonl   one text-only decision per window x condition x arm (1, 1+4)
  arms_manifest.json     arms, conditions, windows, counts and the prompt version
Standard library only. The kit's files are read, never changed.
"""
import argparse
import collections
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms_lib as L


def build(units, arms, conditions, qids=None):
    arms, conditions = list(dict.fromkeys(arms)), list(dict.fromkeys(conditions))
    if not arms or any(a not in L.ARMS for a in arms):
        raise ValueError(f'Arms must be chosen from {L.ARMS}')
    if not conditions or any(c not in L.CONTEXT_CONDITIONS for c in conditions):
        raise ValueError(f'Conditions must be chosen from {L.CONTEXT_CONDITIONS} (C0 has no context to ground)')
    by_qid = collections.defaultdict(dict)
    for u in units:
        if u['cond'] in by_qid[u['qid']]:
            raise ValueError('Duplicate unit: ' + u['custom_id'])
        by_qid[u['qid']][u['cond']] = u
    if qids is not None:
        missing = set(qids) - set(by_qid)
        if missing:
            raise ValueError(f'{len(missing)} requested windows are not in the requests file, e.g. {sorted(missing)[0]}')
        by_qid = {q: by_qid[q] for q in qids}
    if not by_qid:
        raise ValueError('No windows selected')
    arm4, extract, plans = [], [], []
    for qid in sorted(by_qid):
        conds = by_qid[qid]
        need = {'C0', *conditions}
        if need - set(conds):
            raise ValueError(f'{qid}: missing conditions {sorted(need - set(conds))}')
        if any(a in L.EVIDENCE_ARMS for a in arms):
            extract.append(L.extraction_unit(conds['C0']))
        for cond in conditions:
            if '4' in arms:
                arm4.append(L.grounded_unit(conds[cond]))
            for arm in arms:
                if arm in L.EVIDENCE_ARMS:
                    plans.append(L.decision_plan(conds[cond], conds['C0'], arm))
    manifest = dict(arms=arms, conditions=conditions, windows=len(by_qid), qids=sorted(by_qid),
                    counts={'requests_arm-4': len(arm4), 'extract_units': len(extract), 'decision_plans': len(plans),
                            **{f'expected_out_arm-{a}': len(by_qid) * len(conditions) for a in arms}},
                    prompt_version=L.PROMPT_VERSION)
    return arm4, extract, plans, manifest


def write_jsonl(path, rows):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    tmp.replace(path)


def read_qids(path):
    data = json.loads(Path(path).read_text())
    return [x['qid'] if isinstance(x, dict) else x for x in data]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--requests', type=Path, required=True, help="kit builder output (all six conditions per window)")
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--arms', nargs='+', required=True, choices=L.ARMS)
    ap.add_argument('--conditions', nargs='+', required=True, choices=L.CONTEXT_CONDITIONS)
    ap.add_argument('--qids-file', type=Path, help='optional JSON list of qids (or selection.json) to restrict windows')
    a = ap.parse_args()
    units = [json.loads(l) for l in a.requests.read_text().splitlines() if l.strip()]
    arm4, extract, plans, manifest = build(units, a.arms, a.conditions, read_qids(a.qids_file) if a.qids_file else None)
    a.out.mkdir(parents=True, exist_ok=True)
    old = a.out / 'arms_manifest.json'
    if old.exists():
        previous = json.loads(old.read_text())
        if {k: previous.get(k) for k in ('arms', 'conditions', 'qids', 'prompt_version')} != \
                {k: manifest[k] for k in ('arms', 'conditions', 'qids', 'prompt_version')}:
            raise SystemExit('This output directory was built with different arms, conditions, windows or prompts. '
                             'Use a new directory (a new RUN_ID) so results are not mixed.')
    if '4' in a.arms:
        write_jsonl(a.out / 'requests_arm-4.jsonl', arm4)
    if extract:
        write_jsonl(a.out / 'extract_units.jsonl', extract)
        write_jsonl(a.out / 'decision_plans.jsonl', plans)
    old.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest['counts']), 'prompt version', manifest['prompt_version'])


if __name__ == '__main__':
    main()
