"""Verify untrusted workspace proposals in close crops; no actors or labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import jsonschema

TRUTH={'enum':['T','F','U']}
FIELDS=['back_table','mayo_stand','patient_field','non_workspace','unclear']
SYSTEM='''Verify physical objects, not violations. T=clear evidence, F=clear contradiction, U=uncertain. Proposals are untrusted and may be completely wrong.
Blue clothing, vertical drapes/screens, machinery and empty floor are not sterile working surfaces. Do not invent an object just because a box was supplied. Return JSON only.'''
PROMPT='''View 0 provides context with numbered candidate outlines. Each subsequent view is a CLOSE CROP of one proposed object, with its original outline in yellow.
For EACH candidate, identify what the OUTLINED object really is. back_table/Mayo require a horizontal instrument work surface; patient_field requires the operative patient site, not a privacy screen or room floor. non_workspace includes people/clothing, anesthesia machinery, vertical drapes and room/floor.
matches_proposal=T only if your answer concerns that outlined object; do not switch to a different nearby table visible outside it.
sterile=T requires clear designated sterile instrument/operative-field evidence. If uncertain use U; do not infer it from blue fabric alone.
Only for a supported working surface, refine a TIGHT box around its visible SURFACE/instruments in that candidate's CLOSE CROP, normalized to 0–1000. Exclude people and hanging skirts. left<right and top<bottom. Otherwise use box [0,0,0,0].
A proposal can be non_workspace even in an operating room. Give one brief note per candidate, at most 10 words. Return each candidate once in order.'''


def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def schema(job):
    t=dict(type='object',additionalProperties=False,required=['id','field','matches_proposal','sterile','box','note'],properties=dict(id={'enum':[x['id'] for x in job['candidates']]},field={'enum':FIELDS},matches_proposal=TRUTH,sterile=TRUTH,box=dict(type='array',minItems=4,maxItems=4,items=dict(type='integer',minimum=0,maximum=1000)),note=dict(type='string',maxLength=100)))
    return dict(type='object',additionalProperties=False,required=['targets'],properties=dict(targets=dict(type='array',minItems=len(job['candidates']),maxItems=len(job['candidates']),items=t)))


def validate(o,job):
    jsonschema.validate(o,schema(job))
    if [x['id'] for x in o['targets']]!=[x['id'] for x in job['candidates']]:raise ValueError('Return each candidate once in supplied order')
    for t in o['targets']:
        if t['field']=='non_workspace' and t['sterile']=='T':raise ValueError('Non-workspace cannot be a designated sterile working surface')
        if t['field'] not in ['non_workspace','unclear'] and t['sterile']=='T' and t['matches_proposal']=='T':
            b=t['box']
            if not (b[0]<b[2] and b[1]<b[3]):raise ValueError('Supported surfaces need a positive-area refined crop box')


def images(job):return [job['context']]+[x['image'] for x in job['candidates']]


def request_spec(job):
    text=['Context image, untrusted proposed objects outlined and numbered.']+[f'Close crop of candidate {x["id"]}; assess only the yellow outlined object.' for x in job['candidates']]
    return dict(system=SYSTEM,prompt=PROMPT,schema=schema(job),text=text,max_tokens=512,temperature=0,seed=2026)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
    try:
        import multiclass_client
        multiclass_client.run(root,sys.modules[__name__])
    except Exception as exc:
        (root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(exc)))+'\n');raise
