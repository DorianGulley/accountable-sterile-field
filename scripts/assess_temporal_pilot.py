#!/usr/bin/env python3
"""Validate downloaded pilot evidence and produce local graph/paired scoring diagnostics."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

import evidence_c4 as E
import temporal_rules as T


def assess(run_dir, kit, baseline):
    results=run_dir/'results'
    status=json.loads((results/'status.json').read_text())
    if status['stage'] not in {'complete','needs_review','failed'}:
        raise ValueError('Wait for terminal pilot status and a final snapshot')
    manifests=E.read_jsonl(results/'arms/evidence_c4_manifests.jsonl')
    evidence=E.index_rows(E.read_jsonl(results/'evidence_c4_evidence.jsonl'))
    attempts=E.read_jsonl(results/'evidence_c4_attempts.jsonl')
    graph_dir=results/'temporal_rules'
    summary=T.run(results/'arms/evidence_c4_manifests.jsonl',results/'evidence_c4_evidence.jsonl',graph_dir)
    windows=[]; totals=Counter()
    for m in manifests:
        r=evidence.get(m['qid'])
        facts=[f for p in r['parts'] for f in p['facts']] if r else []
        counts=Counter(f['source'] for f in facts)
        totals.update(counts)
        windows.append(dict(qid=m['qid'],W=m['W'],people=len(m['ids']),validated=r is not None,
                            facts=len(facts),sources=dict(counts),
                            known_visual_facts=sum(f['source'] in {'visual','mixed'} and f['value']!='U' for f in facts),
                            errors=[dict(error=a.get('error'),finish=a.get('finish'),validation=a.get('errors',[]),
                                         detail=a.get('detail','')) for a in attempts if a['qid']==m['qid'] and (a.get('errors') or a.get('error'))]))
    comparisons={}
    for label,path in [('graph',graph_dir/'out_arm-temporal-rules-c4.jsonl'),('baseline',baseline)]:
        output=graph_dir/'analysis'/label
        args=[sys.executable,str(Path(__file__).with_name('analyze_baseline.py')),'--results',str(path),
              '--kit',str(kit),'--conditions','C4','--qids-file',str(results/'selection.json'),'--out',str(output)]
        completed=subprocess.run(args,check=True,text=True,capture_output=True)
        (output/'command_output.txt').write_text(completed.stdout)
        with (output/'by_condition.csv').open() as stream:comparisons[label]=list(csv.DictReader(stream))[0]
    report=dict(status=status,graph_summary=summary,windows=windows,fact_sources=dict(totals),paired_metrics=comparisons,
                caveat='Development plumbing/coverage pilot. Four windows cannot establish statistical improvement. Abstentions remain in all denominators.')
    E.durable_write(graph_dir/'pilot_assessment.json',(json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps(dict(coverage=summary['coverage'],validated_windows=sum(w['validated'] for w in windows),
                         windows=[{k:w[k] for k in ('qid','facts','known_visual_facts')} for w in windows],
                         report=str(graph_dir/'pilot_assessment.json')),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_dir',type=Path);ap.add_argument('--kit',type=Path,required=True);ap.add_argument('--baseline',type=Path,required=True)
    a=ap.parse_args();assess(a.run_dir,a.kit,a.baseline)
