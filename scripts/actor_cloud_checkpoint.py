"""Upload terminal evidence before an optional guest-initiated compute stop."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def checkpoint(root):
    c=json.loads((root/'config.json').read_text())
    status=json.loads((root/'status.json').read_text())
    if status.get('stage') not in {'complete','failed','needs_review'}:
        raise ValueError('Cannot checkpoint a nonterminal worker')
    if status['stage']=='complete':
        with (root/'actor_contact_evidence.jsonl').open() as f:
            count=sum(bool(line.strip()) for line in f)
        if count!=status['expected'] or count!=status['completed']:
            raise ValueError('Completion count mismatch; refusing self-stop')
    names=['config.json','status.json','pipeline.log','environment.txt','actor_contact_evidence.jsonl',
           'actor_contact_attempts.jsonl','focused_manifest.json','protocol.json','actor_inputs.json']
    archive=root/'final_snapshot.tgz'
    with tarfile.open(archive,'w:gz') as bundle:
        for name in names:
            if (root/name).is_file():bundle.add(root/name,arcname=name)
        log=Path.home()/'logs/vllm.log'
        if log.is_file():bundle.add(log,arcname='vllm.log')
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    marker=dict(status,archive_sha256=digest,worker_sha256=hashlib.sha256((root/'worker.py').read_bytes()).hexdigest(),inputs_sha256=hashlib.sha256((root/'actor_inputs.json').read_bytes()).hexdigest())
    path=root/'cloud_completion.json';path.write_text(json.dumps(marker,indent=2)+'\n')
    prefix=c['artifact_bucket']+'/'+root.name+'/'
    subprocess.run(['gcloud','storage','cp',str(archive),prefix+'final_snapshot.tgz'],check=True)
    # Publish the completion marker only after the complete archive is durable.
    subprocess.run(['gcloud','storage','cp',str(path),prefix+'cloud_completion.json'],check=True)
    if status['stage']=='complete' and c.get('self_stop_after_cloud_checkpoint'):
        subprocess.run(['sudo','-n','shutdown','-h','now'],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    checkpoint(parser.parse_args().root.resolve())
