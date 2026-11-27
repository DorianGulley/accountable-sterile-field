"""Few-request visual input/grounding audit; not benchmark predictions."""
import argparse,hashlib,json,time,urllib.request
from pathlib import Path


def run(root):
    c=json.loads((root/'config.json').read_text());out=[]
    for name,prompt in [('q0623_3_3.jpg','Describe the visible objects INSIDE the yellow rectangle in one short sentence. Describe physical objects only; do not discuss sterility.'),('q0623_3_2.jpg','Describe the visible objects INSIDE the yellow rectangle in one short sentence. Describe physical objects only; do not discuss sterility.'),('q0623_3_3.jpg','Locate the instrument trays visible in this image. Return only JSON with key bbox_2d: [left,top,right,bottom] normalized to 0–1000. If no trays are visible, use null.')]:
        image=root/'proposal_assets'/name;payload=dict(model=c['model'],messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=image.as_uri())),dict(type='text',text=prompt)])],temperature=0,seed=2026,max_tokens=128);start=time.time()
        with urllib.request.urlopen(urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'}),timeout=180) as f:response=json.load(f)
        out.append(dict(image=name,image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),payload=payload,response=response,seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    (root/'vision_sanity_probe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();run(a.root.resolve())
