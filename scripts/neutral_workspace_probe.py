"""Neutral object grounding; workspace designation is interpreted offline."""
import argparse,hashlib,json,sys
from pathlib import Path
import jsonschema
TRUTH={'enum':['T','F','U']}
ATTRS=['visible_instruments','horizontal_surface','cloth_cover','visible_patient_site']
OBJECT=dict(type='object',additionalProperties=False,required=['bbox_2d','label']+ATTRS,properties=dict(bbox_2d=dict(type='array',minItems=4,maxItems=4,items=dict(type='integer',minimum=0,maximum=1000)),label={'enum':['instrument work surface','operative patient site','unclear']},**{k:TRUTH for k in ATTRS}))
SCHEMA=dict(type='object',additionalProperties=False,required=['objects'],properties=dict(objects=dict(type='array',minItems=0,maxItems=3,items=OBJECT)))
PROMPT='''Locate visible instrument trays on working tables/stands, or an operative patient site, in this image. Return up to THREE actually visible working surfaces/sites. Do not return people, machinery, floor or vertical screens. If none is visible, return {"objects":[]}.
Use the standard grounding key bbox_2d: [left,top,right,bottom], normalized to 0–1000, tightly bounding the visible instruments/working surface or operative site. The yellow outlines, if present, are untrusted search proposals; a real surface may be elsewhere in the image.
Report physical attributes only: visible_instruments; horizontal_surface supporting instruments; cloth_cover on the work surface (not someone's gown); visible_patient_site. T=clearly visible, F=contradicted, U=uncertain. Do not judge contamination or compliance. Return one JSON object with objects, no explanations.'''


def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def request_spec(job):return dict(system=None,prompt=PROMPT,schema=SCHEMA,text=['Image to inspect.'],max_tokens=512,temperature=0,seed=2026,guided=False,image_first=True)


def images(job):return [job['image']]


def parse_raw(raw,job):
    s=raw.strip()
    if s.startswith('```'):
        lines=s.splitlines()
        if lines[-1].strip()!='```':raise ValueError('Unclosed JSON fence')
        s='\n'.join(lines[1:-1])
    obj=json.loads(s)
    return dict(objects=obj) if isinstance(obj,list) else obj


def validate(o,job):
    jsonschema.validate(o,SCHEMA)
    for x in o['objects']:
        b=x['bbox_2d']
        if x['label']!='unclear' and not(b[0]<b[2] and b[1]<b[3]):raise ValueError('Detected surfaces need positive-area bbox_2d coordinates')


def run(root):
    import physical_probe_client as CLIENT
    import trial_visual_api as F
    allinputs=json.loads((root/'all_inputs.json').read_text());control_ids={j['id'] for j in allinputs['jobs'] if j.get('control')}
    saved=F.rows(root/'multiclass_evidence.jsonl',repair=True)
    if not control_ids<={r['id'] for r in saved}:
        if {r['id'] for r in saved}-control_ids:raise ValueError('Noncontrol observations exist before sanity checks')
        (root/'multiclass_inputs.json').write_text(json.dumps(dict(jobs=[j for j in allinputs['jobs'] if j.get('control')]),indent=2)+'\n')
        CLIENT.run(root,sys.modules[__name__]);saved=F.rows(root/'multiclass_evidence.jsonl')
    controls={r['id']:r for r in saved if r['id'] in control_ids}
    table=controls['__control__|instrument_trays']['observation']['objects'];floor=controls['__control__|floor']['observation']['objects']
    assert any(x['label']=='instrument work surface' and x['visible_instruments']=='T' for x in table),'Neutral table recognition control failed'
    assert not any(x['label']!='unclear' for x in floor),'Neutral floor negative control failed'
    (root/'control_receipt.json').write_text(json.dumps(dict(passed=True,controls=sorted(control_ids),not_benchmark_labels=True))+'\n')
    (root/'multiclass_inputs.json').write_text(json.dumps(allinputs,indent=2)+'\n')
    CLIENT.run(root,sys.modules[__name__])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
    try:run(root)
    except Exception as exc:(root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(exc)))+'\n');raise
