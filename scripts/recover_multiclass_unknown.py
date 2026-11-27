"""Recover a format failure only by removing entirely unknown unlocalized targets.

Preserves original results and raw responses. Never repairs a known relation or
invents coordinates. The worker hash identifies the original request generator;
normalization is separately attributed to this script and its receipt.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import os
import multiclass_probe as P


def recover(root):
    if (root/'supervisor.pid').exists():
        try:os.kill(int((root/'supervisor.pid').read_text()),0)
        except ProcessLookupError:pass
        else:raise RuntimeError('Wait for the supervisor to snapshot and stop terminal compute')
    if json.loads((root/'results/status.json').read_text())['stage'] not in ['complete','needs_review','failed']:
        raise RuntimeError('Recovery requires terminal results')
    out=root/'results/multiclass_evidence.jsonl';attempts=root/'results/multiclass_attempts.jsonl'
    rows=[json.loads(s) for s in out.read_text().splitlines() if s.strip()];seen={r['id'] for r in rows}
    jobs=json.loads((root/'multiclass_inputs.json').read_text())['jobs'];config=json.loads((root/'config.json').read_text())
    logs=[json.loads(s) for s in attempts.read_text().splitlines() if s.strip()]
    backup=root/'raw_results_before_normalization';backup.mkdir(exist_ok=True)
    for n in ['multiclass_evidence.jsonl','multiclass_attempts.jsonl','status.json']:
        if not (backup/n).exists():shutil.copy(root/'results'/n,backup/n)
    recovered=[]
    for job in jobs:
        if job['id'] in seen:continue
        candidates=[r for r in logs if r['id']==job['id'] and r.get('finish')=='stop' and r.get('raw')]
        if not candidates:continue
        log=candidates[-1];raw=json.loads(log['raw'])
        if job['task']!='zone':continue
        # Full schema validation plus U-only exception. Any asserted relation
        # with an invalid box fails rather than being removed.
        P.validate(raw,job)
        removed=[t for t in raw['targets'] if not(t['box'][0]<t['box'][2] and t['box'][1]<t['box'][3])]
        if not removed:continue
        normalized=dict(raw,targets=[t for t in raw['targets'] if t not in removed])
        P.validate(normalized,job)
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        row=dict(id=job['id'],qid=job['qid'],n=job['n'],task=job['task'],signature=P.sha(dict(job=job,spec=P.request_spec(job),model=config['model'],server=config['server_settings'])),observation=normalized,observation_sha256=P.sha(normalized),worker_sha256=hashlib.sha256((root/'worker.py').read_bytes()).hexdigest(),normalization=dict(source_sha256=source,raw_sha256=hashlib.sha256(log['raw'].encode()).hexdigest(),removed_unlocalized_unknown_targets=removed,attempt=log['attempt']))
        with out.open('a') as f:f.write(json.dumps(row)+'\n')
        recovered.append(row['id'])
    receipt=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),recovered=recovered,rule='Remove only zero-area targets whose five physical relations are all U; preserve valid target and raw response. No known relation repaired.',original_evidence_sha256=hashlib.sha256((backup/'multiclass_evidence.jsonl').read_bytes()).hexdigest(),attempts_sha256=hashlib.sha256(attempts.read_bytes()).hexdigest(),derived_evidence_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (root/'normalization_receipts.jsonl').open('a') as f:f.write(json.dumps(receipt)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();recover(a.root.resolve())
