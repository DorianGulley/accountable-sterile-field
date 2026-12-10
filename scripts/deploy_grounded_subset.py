"""Install one subset phase on the existing temporary Spot VM; no full run."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from qwen_full_supervisor import command,ssh
from temporal_cloud_control import launch


def deploy(root,bundle,capacity_wait_minutes=0):
    with (root/'deployment.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        c=json.loads((root/'config.json').read_text())
        assert c['project']=='accountable-sterile-field' and c['vm']=='qwen-multiclass-subset'
        assert c['remote_dir'].startswith('/data/runs/multiclass-')
        if (root/'supervisor.pid').exists():
            try:os.kill(int((root/'supervisor.pid').read_text()),0)
            except ProcessLookupError:pass
            else:raise RuntimeError('Supervisor already active')
        common=['--project='+c['project'],'--zone='+c['zone'],'--quiet']
        vm=json.loads(command(['gcloud','compute','instances','describe',c['vm'],*common,'--format=json']))
        with (root/'vm_lifecycle.jsonl').open('a') as f:f.write(json.dumps(vm)+'\n')
        if vm['status']=='TERMINATED':
            deadline=time.monotonic()+capacity_wait_minutes*60
            while True:
                try:
                    command(['gcloud','compute','instances','start',c['vm'],*common],timeout=240)
                    break
                except subprocess.CalledProcessError as exc:
                    detail=exc.stderr or ''
                    if not ('RESOURCE_POOL_EXHAUSTED' in detail or 'not have enough resources' in detail) or time.monotonic()>=deadline:
                        print(detail,flush=True)
                        raise
                    print(time.strftime('%Y-%m-%d %H:%M:%S'),'Waiting for Spot capacity; GPU stopped.',flush=True)
                    time.sleep(30)
        elif vm['status']!='RUNNING':raise RuntimeError('Inspect VM state before installing: '+vm['status'])
        for attempt in range(18):
            try:print(ssh(c,'mkdir -p '+shlex.quote(c['remote_dir'])),flush=True);break
            except Exception:
                if attempt==17:raise
                time.sleep(5)
        command(['gcloud','compute','scp',bundle,c['vm']+':'+c['remote_dir']+'/'+bundle.name,*common])
        digest=hashlib.sha256(bundle.read_bytes()).hexdigest()
        code='from pathlib import Path; import hashlib; p=Path('+repr(c['remote_dir']+'/'+bundle.name)+'); assert hashlib.sha256(p.read_bytes()).hexdigest()=='+repr(digest)
        print(ssh(c,'/home/doriangulley/venv/bin/python -c '+shlex.quote(code)+' && cd '+shlex.quote(c['remote_dir'])+' && tar -xzf '+shlex.quote(bundle.name)),flush=True)
        # A completed previous phase is archived by the caller before this reset.
        if bundle.name!='input_bundle.tgz':
            print(ssh(c,'cd '+shlex.quote(c['remote_dir'])+" && cp status.json status_previous_phase.json && printf '%s\\n' '{\"stage\":\"not_started\"}' > status.json"),flush=True)
        launch(root,poll_seconds=30)
        print('DEPLOYED',root.name,bundle.name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--bundle',default='input_bundle.tgz');p.add_argument('--wait-for-capacity-minutes',type=int,default=0);a=p.parse_args();r=a.root.resolve();deploy(r,r/a.bundle,a.wait_for_capacity_minutes)
