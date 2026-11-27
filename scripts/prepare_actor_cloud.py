"""CPU-only staging of a frozen actor-contact run; no model execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def main(root):
    def state(stage,**kw):
        tmp=root/'preparation_status.json.part'
        tmp.write_text(json.dumps(dict(stage=stage,updated=time.time(),**kw))+'\n')
        tmp.replace(root/'preparation_status.json')
    c=json.loads((root/'config.json').read_text())
    raw=Path(c['preparation_raw_dir']);raw.mkdir(exist_ok=True)
    token=root/'.source-read-token'
    try:
        state('downloading_source')
        sources=json.loads((root/'source_frames.json').read_text())
        missing=[f'gs://bucket-surgery-students-qwen/frames/{session}/{name}' for name,session in sources.items() if not (raw/name).is_file()]
        if missing:
            subprocess.run(['gcloud','storage','cp','--read-paths-from-stdin','--access-token-file='+str(token),str(raw)],input='\n'.join(missing)+'\n',text=True,check=True)
        if any(not (raw/name).is_file() for name in sources):
            raise RuntimeError('Incomplete source download')
        token.unlink(missing_ok=True)
        state('rendering_eligible_targets',source_frames=len(sources))
        sys.path.insert(0,str(root))
        import preparer
        manifests=json.loads((root/'focused_manifest.json').read_text())
        preparer.prepare(root,[m['qid'] for m in manifests])
        data=json.loads((root/'actor_inputs.json').read_text())
        expected=json.loads((root/'protocol.json').read_text())['scope']['eligible_queries']
        if len(data['frames'])!=expected:
            raise ValueError(f'Expected {expected} eligible observations, got {len(data["frames"])}')
        state('archiving',queries=expected)
        archive=root/'actor_assets.tar'
        with tarfile.open(archive,'w') as bundle:
            for item in data['frames']:
                for view in ['context','torso']:
                    v=item['views'][view];path=root/'actor_assets'/v['file']
                    if hashlib.sha256(path.read_bytes()).hexdigest()!=v['sha256']:
                        raise ValueError('Asset checksum mismatch')
                    bundle.add(path,arcname='actor_assets/'+v['file'])
        receipt={}
        for name in ['actor_assets.tar','actor_inputs.json','focused_manifest.json','worker.py','preparer.py','protocol.json','config.json']:
            h=hashlib.sha256()
            with (root/name).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
            receipt[name]=dict(sha256=h.hexdigest(),bytes=(root/name).stat().st_size)
        (root/'bundle_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        state('uploading_archive',queries=expected)
        destination=c['artifact_bucket']+'/'+root.name+'/'
        subprocess.run(['gcloud','storage','cp',*[str(root/n) for n in [*receipt,'bundle_receipt.json']],destination],check=True)
        state('complete',queries=expected,destination=destination,archive_sha256=receipt['actor_assets.tar']['sha256'])
    except Exception as exc:
        state('failed',error=str(exc));raise
    finally:
        token.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root.resolve())
