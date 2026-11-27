"""Install a checked private asset bundle and supervise the frozen full run."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from qwen_full_supervisor import command,remote_python
from temporal_cloud_control import launch


def main(root):
    # Preparation must finish and the CPU helper must stop before GPU allocation.
    for _ in range(180):
        status=root/'preparation_status.json'
        if status.exists():
            s=json.loads(status.read_text())
            if s['stage']=='failed':raise RuntimeError('CPU preparation failed; no GPU started')
            if s['stage']=='complete' and (root/'actor_inputs.json').exists() and (root/'bundle_receipt.json').exists():break
        time.sleep(30)
    else:raise RuntimeError('CPU bundle not ready within bounded wait')
    c=json.loads((root/'config.json').read_text());receipt=json.loads((root/'bundle_receipt.json').read_text())
    for name in ['actor_inputs.json','focused_manifest.json','worker.py']:
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=receipt[name]['sha256']:
            raise ValueError('Local prepared bundle mismatch: '+name)
    common=['--project='+c['project'],'--zone='+c['zone'],'--quiet']
    cpu=json.loads((root/'cpu_config.json').read_text())
    # Idempotent: a terminal helper may still be finishing its stop operation.
    for _ in range(40):
        state=command(['gcloud','compute','instances','describe',cpu['vm'],'--project='+c['project'],'--zone='+cpu['zone'],'--format=value(status)']).strip()
        if state=='TERMINATED':break
        time.sleep(10)
    else:raise RuntimeError('CPU helper has not stopped; no GPU started')
    command(['gcloud','compute','instances','set-scheduling',c['vm'],*common,'--max-run-duration='+str(c['vm_max_minutes'])+'m','--instance-termination-action=STOP'])
    for _ in range(120):
        state=command(['gcloud','compute','instances','describe',c['vm'],*common,'--format=value(status)']).strip()
        if state=='RUNNING':break
        if state=='TERMINATED':
            try:command(['gcloud','compute','instances','start',c['vm'],*common],timeout=180)
            except subprocess.TimeoutExpired:
                print('Start operation pending; checking state before retry',flush=True)
            except subprocess.CalledProcessError as exc:
                if 'RESOURCE_POOL_EXHAUSTED' not in exc.stderr:raise
                print('Waiting for Spot capacity; prepared bundle is durable and GPU is off',flush=True)
            else:break
        time.sleep(30)
    else:raise RuntimeError('Bounded Spot capacity wait exhausted')
    for attempt in range(24):
        try:remote_python(c,'from pathlib import Path\nPath('+repr(c['remote_dir'])+').mkdir(parents=True,exist_ok=True)');break
        except subprocess.CalledProcessError:
            if attempt==23:raise
            time.sleep(5)
    command(['gcloud','compute','scp',*[root/n for n in ['actor_inputs.json','focused_manifest.json','protocol.json','trial_visual_api.py','bundle_receipt.json','actor_cloud_checkpoint.py']],c['vm']+':'+c['remote_dir']+'/',*common])
    source=c['artifact_bucket']+'/'+root.name+'/actor_assets.tar'
    program="""from pathlib import Path
import subprocess,hashlib,tarfile,json
r=Path(ROOT)
def state(stage,**kw):
 p=r/'asset_installation_receipt.json.part'
 p.write_text(json.dumps(dict(stage=stage,**kw))+'\\n')
 p.replace(r/'asset_installation_receipt.json')
try:
 state('downloading')
 p=r/'actor_assets.tar'
 subprocess.run(['gcloud','storage','cp',SOURCE,str(p)],check=True)
 state('checking_archive')
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 expected=json.loads((r/'bundle_receipt.json').read_text())['actor_assets.tar']['sha256']
 if h.hexdigest()!=expected:raise ValueError('Downloaded archive checksum mismatch')
 state('extracting',sha256=expected)
 with tarfile.open(p) as t:t.extractall(r)
 state('checking_checkpoint_write_access',sha256=expected)
 subprocess.run(['gcloud','storage','cp',str(r/'asset_installation_receipt.json'),WRITE_PROBE],check=True)
 state('complete',sha256=expected,verified=True)
except Exception as exc:
 state('failed',error=str(exc));raise
""".replace('Path(ROOT)','Path('+repr(c['remote_dir'])+')').replace('SOURCE',repr(source)).replace('WRITE_PROBE',repr(c['artifact_bucket']+'/'+root.name+'/checkpoint_write_probe.json'))
    try:
        remote_python(c,"from pathlib import Path\nimport subprocess\nr=Path("+repr(c['remote_dir'])+")\n(r/'install_assets.py').write_text("+repr(program)+")\nwith (r/'asset_installation.log').open('ab') as log:\n subprocess.Popen(['flock','-n','-o',str(r/'asset_installation.lock'),'python3',str(r/'install_assets.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)")
        for _ in range(180):
            try:
                info=json.loads(remote_python(c,"from pathlib import Path\nimport json\np=Path("+repr(c['remote_dir'])+")/'asset_installation_receipt.json'\nprint(p.read_text() if p.exists() else json.dumps({'stage':'starting'}))"))
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
                time.sleep(15);continue
            print('Asset installation:',info['stage'],flush=True)
            if info['stage']=='failed':raise RuntimeError(info['error'])
            if info['stage']=='complete':
                (root/'asset_installation_receipt.json').write_text(json.dumps(info,indent=2)+'\n');break
            time.sleep(15)
        else:raise RuntimeError('Asset installation exceeded bounded wait')
        launch(root,poll_seconds=60)
    except Exception:
        command(['gcloud','compute','instances','stop',c['vm'],*common])
        raise
    print('Full run installed and supervised.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    main(parser.parse_args().root.resolve())
