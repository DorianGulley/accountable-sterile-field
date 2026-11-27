"""Local supervision and result snapshots for the full v2 notebook; standard library only."""
import argparse
import hashlib
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time

RESULT_FILES = {'config.json', 'selection.json', 'status.json', 'out_qwen_bf16.jsonl',
                'pipeline.log', 'build.log', 'run.log', 'smoke.log', 'out_smoke.jsonl', 'smoke_validation.json', 'recovery_report.json',
                'environment.txt', 'vllm.log', 'manifest.csv',
                'evidence_c4_evidence.jsonl', 'evidence_c4_attempts.jsonl', 'evidence_c4_parts.jsonl',
                'evidence_c4_extraction_status.json', 'arms/evidence_c4_manifests.jsonl',
                'arms/evidence_c4_make.json', 'focused_evidence.jsonl', 'focused_attempts.jsonl',
                'focused_manifest.json', 'protocol.json', 'field_intrusion_evidence.jsonl',
                'field_intrusion_attempts.jsonl', 'field_intrusion_probe.json', 'actor_contact_evidence.jsonl',
                'actor_contact_attempts.jsonl', 'actor_inputs.json', 'visual_sanity.json'}
RESULT_FILES.update({'multiclass_evidence.jsonl','multiclass_attempts.jsonl','multiclass_inputs.json'})
RESULT_FILES.add('workspace_nodes.json')
RESULT_FILES.update({'control_receipt.json','all_inputs.json'})


def command(args, **kwargs):
    args = list(map(str, args))
    # Authentication/SSH/network failures must return control to the retry loop.
    kwargs.setdefault('timeout', 300 if args[:3] == ['gcloud', 'compute', 'scp'] else 120)
    kwargs.setdefault('env', dict(os.environ, CLOUDSDK_PYTHON=sys.executable))
    return subprocess.run(args, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs).stdout


def ssh(config, source):
    return command(['gcloud', 'compute', 'ssh', config['vm'],
                    '--project=' + config['project'], '--zone=' + config['zone'],
                    '--quiet', '--ssh-flag=-oBatchMode=yes', '--ssh-flag=-oConnectTimeout=15',
                    '--ssh-flag=-oServerAliveInterval=15', '--ssh-flag=-oServerAliveCountMax=3',
                    '--command', source])


def remote_python(config, source):
    return ssh(config, 'python3 -c ' + shlex.quote(source))


def extract_snapshot(archive, result_dir):
    result_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            if member.name not in RESULT_FILES or not member.isfile():
                raise ValueError('Unexpected snapshot member: ' + member.name)
            target = result_dir / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + '.part')
            with bundle.extractfile(member) as src, temporary.open('wb') as dst:
                import shutil
                shutil.copyfileobj(src, dst)
            temporary.replace(target)


def snapshot(config, run_dir):
    # Each file is copied as bytes; an in-progress last JSONL line can be incomplete.
    source = '''from pathlib import Path
import tarfile
root=Path(ROOT)
with tarfile.open(root/'results.tgz', 'w:gz') as bundle:
    for name in NAMES:
        path = root/name
        if path.is_file(): bundle.add(path, arcname=name)
    manifest = root/'pkg/manifest.csv'
    if manifest.is_file(): bundle.add(manifest, arcname='manifest.csv')
    log = Path.home()/'logs/vllm.log'
    if log.is_file(): bundle.add(log, arcname='vllm.log')
'''.replace('Path(ROOT)', 'Path(' + repr(config['remote_dir']) + ')').replace(
        'NAMES', repr(sorted(RESULT_FILES - {'manifest.csv', 'vllm.log'})))
    remote_python(config, source)
    temporary = run_dir / 'results.tgz.part'
    command(['gcloud', 'compute', 'scp', config['vm'] + ':' + config['remote_dir'] + '/results.tgz',
             temporary, '--project=' + config['project'], '--zone=' + config['zone'], '--quiet'])
    archive = run_dir / 'results.tgz'
    temporary.replace(archive)
    extract_snapshot(archive, run_dir / 'results')


def inspect_remote(config):
    source = '''import json, subprocess
from pathlib import Path
root=Path(ROOT)
p=root/'status.json'
status=json.loads(p.read_text()) if p.exists() else {'stage':'not_started'}
busy=subprocess.run(['flock', '-n', str(root/'pipeline.lock'), 'true']).returncode != 0
print(json.dumps({'status':status, 'busy':busy}))
'''.replace('Path(ROOT)', 'Path(' + repr(config['remote_dir']) + ')')
    return json.loads(remote_python(config, source))


def restore_cloud_completion(config,run_dir):
    """Recover a completed self-stopped run without buying another GPU start."""
    if not config.get('cloud_final_checkpoint'):return False
    prefix=config['artifact_bucket']+'/'+run_dir.name+'/'
    try:
        marker=json.loads(command(['gcloud','storage','cat',prefix+'cloud_completion.json']))
    except subprocess.CalledProcessError as exc:
        if any(s in exc.stderr.lower() for s in ['404','not found','no urls matched','matched no objects or files','does not exist','no such object']):return False
        raise
    if marker.get('stage')!='complete':return False
    for name,key in [('worker.py','worker_sha256'),('actor_inputs.json','inputs_sha256')]:
        if hashlib.sha256((run_dir/name).read_bytes()).hexdigest()!=marker.get(key):
            raise ValueError('Cloud completion provenance mismatch: '+name)
    temporary=run_dir/'cloud_final_snapshot.tgz.part'
    command(['gcloud','storage','cp',prefix+'final_snapshot.tgz',temporary,'--quiet'])
    if hashlib.sha256(temporary.read_bytes()).hexdigest()!=marker['archive_sha256']:
        raise ValueError('Cloud final snapshot checksum mismatch')
    archive=run_dir/'cloud_final_snapshot.tgz';temporary.replace(archive)
    extract_snapshot(archive,run_dir/'results')
    (run_dir/'cloud_completion.json').write_text(json.dumps(marker,indent=2)+'\n')
    return True


def cycle(config, run_dir, starts, max_starts):
    state = command(['gcloud', 'compute', 'instances', 'describe', config['vm'],
                     '--project=' + config['project'], '--zone=' + config['zone'],
                     '--format=value(status)', '--quiet']).strip()
    if state == 'TERMINATED':
        if restore_cloud_completion(config,run_dir):return 'complete',starts
        saved_status = run_dir/'results/status.json'
        if saved_status.exists():
            stage = json.loads(saved_status.read_text()).get('stage')
            if stage in {'complete', 'failed', 'needs_review'}:
                return stage, starts
        if starts >= max_starts:
            return 'start_limit', starts
        command(['gcloud', 'compute', 'instances', 'start', config['vm'],
                 '--project=' + config['project'], '--zone=' + config['zone'], '--quiet'])
        return 'restarting', starts + 1
    if state != 'RUNNING':
        return 'waiting:' + state, starts
    info = inspect_remote(config)
    snapshot(config, run_dir)
    stage = info['status']['stage']
    if not info['busy'] and stage in {'complete', 'needs_review', 'failed'}:
        # Avoid GPU idle billing while awaiting local analysis/upload or a repair.
        command(['gcloud', 'compute', 'instances', 'stop', config['vm'],
                 '--project=' + config['project'], '--zone=' + config['zone'], '--quiet'])
        return stage, starts
    if not info['busy']:
        remote_python(config, "import subprocess\nfrom pathlib import Path\nroot=Path(" +
                      repr(config['remote_dir']) + ")\nwith (root/'pipeline.log').open('ab') as log:\n"
                      "    subprocess.Popen(['bash','pipeline.sh'], cwd=root, stdout=log, "
                      "stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)\n")
        return 'launched', starts
    if stage in {'complete', 'needs_review', 'failed'}:
        # The worker can persist terminal status just before releasing its lock.
        # Keep supervising until the next cycle can snapshot and stop the VM.
        return 'finishing:' + stage, starts
    return stage, starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--max-starts', type=int, default=100)
    parser.add_argument('--poll-seconds', type=int, default=300)
    args = parser.parse_args()
    if args.max_starts < 0 or args.poll_seconds < 1:
        parser.error('Invalid restart limit or polling interval')
    run_dir = args.config.resolve().parent
    config = json.loads(args.config.read_text())
    with (run_dir/'supervisor.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A supervisor is already running for this run')
        (run_dir/'supervisor.pid').write_text(str(os.getpid()))
        print(time.strftime('%Y-%m-%d %H:%M:%S'), 'Supervisor started; PID:', os.getpid(),
              '| VM:', config['vm'], '| zone:', config['zone'],
              '| poll seconds:', args.poll_seconds, flush=True)
        ledger = run_dir/'supervisor_starts.json'
        starts = json.loads(ledger.read_text())['starts'] if ledger.exists() else 0
        try:
            while True:
                state = 'connection_error'
                try:
                    state, starts = cycle(config, run_dir, starts, args.max_starts)
                    ledger.write_text(json.dumps({'starts': starts}))
                    print(time.strftime('%Y-%m-%d %H:%M:%S'), state, 'automatic starts:', starts, flush=True)
                    if state in {'complete', 'failed', 'needs_review', 'start_limit'}:
                        break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
                    print('Retryable connection/snapshot error:', str(exc),
                          getattr(exc, 'stderr', ''), flush=True)
                delay = min(args.poll_seconds, 15) if state == 'restarting' or state.startswith('waiting:') else args.poll_seconds
                if state == 'connection_error':
                    delay = min(delay, 60)
                time.sleep(delay)
        finally:
            (run_dir/'supervisor.pid').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
