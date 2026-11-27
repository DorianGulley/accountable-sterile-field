"""Stage a run on an existing CPU helper using narrowly scoped source reads."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

from qwen_full_supervisor import command,remote_python


def launch(root):
    c=json.loads((root/'config.json').read_text())
    cpu=dict(c,vm='qwen-contact-prep-cpu',zone='us-central1-c')
    (root/'cpu_config.json').write_text(json.dumps(cpu,indent=2)+'\n')
    common=['--project='+c['project'],'--zone='+cpu['zone'],'--quiet']
    remote_python(cpu,'from pathlib import Path\np=Path('+repr(c['remote_dir'])+')\np.mkdir(parents=True,exist_ok=True)\np.chmod(0o700)')
    names=['config.json','focused_manifest.json','source_frames.json','baseline_c4.jsonl','protocol.json','worker.py','preparer.py','graph_evidence_contract.py']
    kit=root.parent/'full-v2-001/student_kit_v2.tgz'
    command(['gcloud','compute','scp',*[root/n for n in names],kit,Path(__file__).with_name('prepare_actor_cloud.py'),cpu['vm']+':'+c['remote_dir']+'/',*common])
    remote_python(cpu,"from pathlib import Path\nimport tarfile\nr=Path("+repr(c['remote_dir'])+")\n(r/'kit').mkdir(exist_ok=True)\nwith tarfile.open(r/'student_kit_v2.tgz') as t:t.extractall(r/'kit')")
    boundary={'accessBoundary':{'accessBoundaryRules':[{'availableResource':'//storage.googleapis.com/projects/_/buckets/bucket-surgery-students-qwen','availablePermissions':['inRole:roles/storage.objectViewer'],'availabilityCondition':{'expression':"resource.name.startsWith('projects/_/buckets/bucket-surgery-students-qwen/objects/frames/')"}}]}}
    source=command(['gcloud','auth','print-access-token','--account=gulley0115@gmail.com']).strip()
    form=urllib.parse.urlencode(dict(grant_type='urn:ietf:params:oauth:grant-type:token-exchange',subject_token_type='urn:ietf:params:oauth:token-type:access_token',requested_token_type='urn:ietf:params:oauth:token-type:access_token',subject_token=source,options=json.dumps(boundary))).encode()
    req=urllib.request.Request('https://sts.googleapis.com/v1/token',form,{'Content-Type':'application/x-www-form-urlencoded'})
    with urllib.request.urlopen(req,timeout=30) as response:credential=json.load(response)
    # Verify the restricted credential without exposing it in arguments or logs.
    sources=json.loads((root/'source_frames.json').read_text());name,session=next(iter(sources.items()))
    req=urllib.request.Request(f'https://storage.googleapis.com/bucket-surgery-students-qwen/frames/{session}/{name}',headers={'Authorization':'Bearer '+credential['access_token']},method='HEAD')
    with urllib.request.urlopen(req,timeout=30) as response:
        if response.status!=200:raise RuntimeError('Restricted source credential check failed')
    with tempfile.TemporaryDirectory() as tmp:
        token=Path(tmp)/'.source-read-token';token.write_text(credential['access_token']);token.chmod(0o600)
        command(['gcloud','compute','scp',token,cpu['vm']+':'+c['remote_dir']+'/.source-read-token',*common])
    receipt=dict(boundary=boundary,expires_in=credential.get('expires_in'),issued_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),transfer='SSH; private mode-0600 file, removed after source download or any worker failure; no refresh credential copied')
    (root/'source_access_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    del source,form,credential
    remote_python(cpu,"from pathlib import Path\nimport subprocess\nr=Path("+repr(c['remote_dir'])+")\n(r/'.source-read-token').chmod(0o600)\nwith (r/'preparation.log').open('ab') as log:\n subprocess.Popen(['flock','-n','-o',str(r/'preparation.lock'),str(Path.home()/'venv/bin/python'),str(r/'prepare_actor_cloud.py'),str(r)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)")
    print('CPU-only preparation launched; source read access is prefix restricted and short lived.',flush=True)
    for _ in range(120):
        info=json.loads(remote_python(cpu,"from pathlib import Path\nimport json\nr=Path("+repr(c['remote_dir'])+")\np=r/'preparation_status.json'\ns=json.loads(p.read_text()) if p.exists() else {'stage':'starting'}\ns['downloaded_files']=len(list((r/'raw').glob('*.jpg')))\ns['rendered_files']=len(list((r/'actor_assets').glob('*.jpg')))\nprint(json.dumps(s))"))
        (root/'preparation_status.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info),flush=True)
        if info['stage'] in ['complete','failed']:
            if info['stage']=='complete':
                command(['gcloud','compute','scp',*[cpu['vm']+':'+c['remote_dir']+'/'+n for n in ['actor_inputs.json','bundle_receipt.json']],str(root)+'/',*common])
            command(['gcloud','compute','instances','stop',cpu['vm'],*common])
            if info['stage']=='failed':raise RuntimeError(info.get('error','CPU preparation failed'))
            return
        time.sleep(45)
    raise RuntimeError('CPU preparation exceeded controller wait; hard runtime cap remains active')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    launch(parser.parse_args().root.resolve())
