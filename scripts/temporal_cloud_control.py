#!/usr/bin/env python3
"""Install an isolated temporal run on an existing VM and supervise it locally."""
import argparse
import json
import fcntl
import time
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def launch(run_dir, poll_seconds=60, wait_for_capacity=False):
    from qwen_full_supervisor import command, remote_python
    c=json.loads((run_dir/'config.json').read_text())
    if wait_for_capacity:
        with (run_dir/'cloud_launcher.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                state=command(['gcloud','compute','instances','describe',c['vm'],'--project='+c['project'],
                               '--zone='+c['zone'],'--format=value(status)','--quiet']).strip()
                if state=='RUNNING': break
                if state=='TERMINATED':
                    try:
                        command(['gcloud','compute','instances','start',c['vm'],'--project='+c['project'],
                                 '--zone='+c['zone'],'--quiet'],timeout=180)
                    except subprocess.CalledProcessError as exc:
                        if 'RESOURCE_POOL_EXHAUSTED' not in exc.stderr and 'not have enough resources' not in exc.stderr:
                            raise
                        print(time.strftime('%Y-%m-%d %H:%M:%S'),'Waiting for Spot capacity; no GPU running.',flush=True)
                    else:
                        break
                time.sleep(15 if state!='TERMINATED' else 60)
    old_pid=run_dir/'supervisor.pid'
    if old_pid.exists():
        try: os.kill(int(old_pid.read_text()),0)
        except ProcessLookupError: pass
        else: raise RuntimeError('Supervisor already active; inspect its log instead of launching twice')
    preparation = ('from pathlib import Path\np=Path('+repr(c['remote_dir'])+')\np.mkdir(parents=True,exist_ok=True)\n'+
                  'expected='+repr((run_dir/'config.json').read_text())+'\n'+
                  "saved=p/'config.json'\nif saved.exists() and saved.read_text()!=expected: raise RuntimeError('Remote configuration mismatch')\n"+
                  "(p/'arm_scripts').mkdir(exist_ok=True)\n")
    for attempt in range(12):
        try:
            remote_python(c,preparation)
            break
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 255 or attempt == 11:
                raise
            time.sleep(5)
    common=['--project='+c['project'],'--zone='+c['zone'],'--quiet']
    command(['gcloud','compute','scp',*[run_dir/n for n in ('config.json','worker.py','pipeline.sh')],c['vm']+':'+c['remote_dir']+'/',*common])
    command(['gcloud','compute','scp',*[ROOT/'scripts'/n for n in ('evidence_c4.py','arms_lib.py','c4_evidence.schema.json','graph_evidence_contract.py')],c['vm']+':'+c['remote_dir']+'/arm_scripts/',*common])
    with (run_dir/'supervisor.log').open('ab') as log:
        process=subprocess.Popen(['caffeinate','-i',sys.executable,str(ROOT/'scripts/qwen_full_supervisor.py'),str(run_dir/'config.json'),
                                  '--poll-seconds',str(poll_seconds),'--max-starts',str(c.get('max_supervisor_starts',100))],cwd=ROOT,env=dict(os.environ,CLOUDSDK_PYTHON=sys.executable),
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('Supervisor wrapper PID:',process.pid,'log:',run_dir/'supervisor.log')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run_dir',type=Path);ap.add_argument('--poll-seconds',type=int,default=60)
    ap.add_argument('--wait-for-capacity',action='store_true')
    a=ap.parse_args();launch(a.run_dir.resolve(),a.poll_seconds,a.wait_for_capacity)
