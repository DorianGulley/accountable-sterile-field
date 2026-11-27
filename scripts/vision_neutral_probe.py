"""Neutral physical-grounding control; does not score benchmark classes."""
import argparse,hashlib,json,time,urllib.request
from pathlib import Path
TRUTH={'enum':['T','F','U']}
SCHEMA=dict(type='object',additionalProperties=False,required=['bbox_2d','label','visible_instruments','horizontal_surface','visible_patient_site'],properties=dict(bbox_2d=dict(type='array',minItems=4,maxItems=4,items=dict(type='integer',minimum=0,maximum=1000)),label={'enum':['instrument working surface','operative patient site','other','unclear']},visible_instruments=TRUTH,horizontal_surface=TRUTH,visible_patient_site=TRUTH))
PROMPT='''Locate the strongest visible instrument working surface or operative patient site anywhere in this image. The yellow outline is only an untrusted search proposal, not a required object.
Return bbox_2d [left,top,right,bottom] in relative 0–1000 coordinates, and its label. Use other with [0,0,0,0] if neither is present.
Report only physical visual attributes: visible_instruments, horizontal_surface supporting instruments, visible_patient_site. T=clear, F=contradicted, U=uncertain. Do not make contamination or compliance judgments. Return JSON.'''


def run(root):
    c=json.loads((root/'config.json').read_text());out=[]
    for name in ['q0623_3_3.jpg','q0623_3_2.jpg']:
        path=root/'proposal_assets'/name;payload=dict(model=c['model'],messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=path.as_uri())),dict(type='text',text=PROMPT)])],temperature=0,seed=2026,max_tokens=192,structured_outputs={'json':SCHEMA});start=time.time()
        with urllib.request.urlopen(urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'}),timeout=180) as f:response=json.load(f)
        out.append(dict(image=name,image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),payload=payload,response=response,seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    (root/'vision_neutral_probe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();run(a.root.resolve())
