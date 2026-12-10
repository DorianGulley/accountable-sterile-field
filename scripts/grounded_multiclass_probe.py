"""Shared workspace grounding and actor-bound physical relation sensors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import jsonschema

TRUTH={'enum':['T','F','U']}
KINDS=['back_table','mayo_stand','patient_field']
CLOTHING={'enum':['scrub_uniform','covering_gown','unclear']}
RELATIONS=['sterile','visual_close','back_faces','contact','instrument_handling','object_belongs']
SYSTEM='''Extract physical evidence only, never violation classes. T=clearly supported; F=clearly contradicted; U=uncertain or occluded.
Person A is RED; in pair sequences person B is BLUE. Workspace outlines are YELLOW/GREEN and labeled W0, W1, etc., not people.
Supplied coordinates and colored brackets identify targets; do not rely on tiny ID OCR. Never borrow another person's hands.
Do not infer contact, orientation or closeness from overlapping boxes, zone membership or blue clothing.
Very close is an exploratory visual judgment, not measured feet. Preserve U for ambiguous depth. Return only JSON; notes at most 16 words.'''
WORKSPACE_PROMPT='''Locate visible designated sterile WORK SURFACES: instrument back tables, Mayo stands and the operative patient field.
This request concerns surfaces, not people. A gown, standing person's torso, vertical privacy screen, machinery or anesthesia equipment is NOT a work surface.
Return up to four tight boxes around the horizontal working surface/instruments or operative field, EXCLUDING people and hanging vertical cloth skirts. Partial surfaces at image edges are allowed.
Coordinates [left,top,right,bottom] use 0–1000 within THIS image. Faint grid lines mark 250,500,750. left<right and top<bottom.
sterile=T requires visible evidence of a designated sterile instrument/operative field; blue fabric alone is insufficient. Use U if uncertain. If no surface can be localized, return an empty targets list.'''
ZONE_PROMPT='''Both views show the SAME RED person at the SAME instant. View 0 marks proposed workspace surfaces in YELLOW/GREEN. View 1 is a torso/detail view of that person.
Report relations for EACH supplied workspace ID, separately. Keep that fixed target identity: do not switch to a different table, another person's clothing, or their hands. The supplied workspace kind is a proposal, not proof.
sterile verifies that the outlined target is a designated sterile working surface, not merely blue clothing/equipment. Use U if obscured; F only if clearly a wrong target.
visual_close means the person's body and THAT surface are visibly very close in physical space with little intervening gap. Projection overlap alone is insufficient. back_faces means the person's BACK faces that surface.
contact means direct TARGET PERSON body/hand contact with THAT surface/drape. Hovering is not contact. instrument_handling means that person manipulates instruments/components at THAT workspace; object_belongs means that object visibly belongs to that field, not a phone/reader.
F for contact/handling requires the relevant body parts to be visible and clearly not doing it. Hidden hands require U.
clothing distinguishes a covering surgical-style gown from ordinary scrub clothing; color alone is insufficient. If the actor is uncertain, every actor-to-target relation must be U.'''
PAIR_PROMPT='''The first THREE images are ordered motion frames in a FIXED crop. The last TWO are same-instant DETAIL views of red actor A and blue actor B, not extra motion frames.
Decide if A actually moves PAST B and the reverse. Standing together, arm movement or object transfer is not passing. Partial passing within a short clip can be supported, but slight ambiguous pose changes require U.
Use support_frame_indices only for motion frames 0,1,2. For each motion frame assess whether A's CHEST faces B's BACK, and the reverse, plus visual_close. Face-to-face and back-to-back satisfy neither direction.
Use the torso details to clarify identity/orientation, while preserving U for occlusion. Do not infer motion from a change in detail-crop scale.'''


def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def schema(job):
    if job['task']=='workspace':
        target=dict(type='object',additionalProperties=False,required=['kind','box','sterile'],properties=dict(kind={'enum':KINDS},box=dict(type='array',minItems=4,maxItems=4,items=dict(type='integer',minimum=0,maximum=1000)),sterile=TRUTH))
        return dict(type='object',additionalProperties=False,required=['targets','note'],properties=dict(targets=dict(type='array',minItems=0,maxItems=4,items=target),note=dict(type='string',maxLength=180)))
    if job['task']=='zone':
        target=dict(type='object',additionalProperties=False,required=['workspace_id']+RELATIONS,properties=dict(workspace_id={'enum':[x['id'] for x in job['workspaces']]},**{k:TRUTH for k in RELATIONS}))
        return dict(type='object',additionalProperties=False,required=['actor_visible','clothing','targets','note'],properties=dict(actor_visible=TRUTH,clothing=CLOTHING,targets=dict(type='array',minItems=len(job['workspaces']),maxItems=len(job['workspaces']),items=target),note=dict(type='string',maxLength=180)))
    frame=dict(type='object',additionalProperties=False,required=['frame_index','a_front_b_back','b_front_a_back','visual_close'],properties=dict(frame_index=dict(type='integer',minimum=0,maximum=2),a_front_b_back=TRUTH,b_front_a_back=TRUTH,visual_close=TRUTH))
    return dict(type='object',additionalProperties=False,required=['a_passes_b','b_passes_a','support_frame_indices','frames','note'],properties=dict(a_passes_b=TRUTH,b_passes_a=TRUTH,support_frame_indices=dict(type='array',minItems=2,maxItems=3,uniqueItems=True,items=dict(type='integer',minimum=0,maximum=2)),frames=dict(type='array',minItems=3,maxItems=3,items=frame),note=dict(type='string',maxLength=180)))


def validate(o,job):
    jsonschema.validate(o,schema(job))
    if job['task']=='workspace':
        for target in o['targets']:
            b=target['box']
            if not (b[0]<b[2] and b[1]<b[3]):raise ValueError('Return positive-area surface boxes, or omit an unlocalized surface')
    elif job['task']=='zone':
        if [x['workspace_id'] for x in o['targets']]!=[x['id'] for x in job['workspaces']]:raise ValueError('Return each supplied workspace once, in supplied order')
        if o['actor_visible']!='T' and any(t[k]!='U' for t in o['targets'] for k in RELATIONS if k!='sterile'):raise ValueError('Uncertain actor requires unknown actor relations')
    elif [x['frame_index'] for x in o['frames']]!=[0,1,2]:raise ValueError('Motion frame indices must be 0,1,2 in order; detail images are not motion frames')


def images(job):
    if job['task']=='workspace':return [job['image']]
    if job['task']=='zone':return [job['views'][k] for k in ['context','torso']]
    return [f['image'] for f in job['frames']]+[d['image'] for d in job['details']]


def request_spec(job):
    task=job['task']
    if task=='workspace':
        text=['Unmarked room tile; local image coordinates 0–1000.'];prompt=WORKSPACE_PROMPT;tokens=384
    elif task=='zone':
        text=[f'View 0: RED actor {job["person"]} box {job["views"]["context"]["box"]}; t={job["t"]}s. Workspace proposals: '+json.dumps([{k:w[k] for k in ['id','kind','normalized_box','color']} for w in job['workspaces']]),f'View 1: SAME RED actor {job["person"]}; box {job["views"]["torso"]["box"]}; t={job["t"]}s.'];prompt=ZONE_PROMPT;tokens=384
    else:
        text=[f'MOTION frame {i}, t={f["t"]}s: RED A={job["a"]} box {f["a_normalized"]}; BLUE B={job["b"]} box {f["b_normalized"]}' for i,f in enumerate(job['frames'])]
        text += [f'DETAIL only: {d["actor"]}={d["person"]}; t={d["t"]}s; box {d["box"]}. Not a motion frame.' for d in job['details']];prompt=PAIR_PROMPT;tokens=384
    return dict(system=SYSTEM,prompt=prompt,schema=schema(job),text=text,max_tokens=tokens,temperature=0,seed=2026)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
    try:
        import multiclass_client
        multiclass_client.run(root,sys.modules[__name__])
    except Exception as exc:
        (root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(exc)))+'\n');raise
