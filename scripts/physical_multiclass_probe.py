"""Atomic actor/workspace relations and person-pair motion; no class decisions."""
import argparse,json,sys
from pathlib import Path
import jsonschema
import grounded_multiclass_probe as PAIR
sha=PAIR.sha
TRUTH=PAIR.TRUTH
RELATIONS=['target_supported','visual_close','back_faces','contact','instrument_handling','object_belongs']
SYSTEM='''Report physical visual evidence only. T=clear support, F=clear contradiction, U=uncertain/occluded. Never assign violation classes or compliance status.
A person is identified by RED corner brackets and supplied coordinates. In pair sequences B is BLUE. Workspace patches are YELLOW and labeled W. Do not borrow a neighbor's hands or infer relations from overlapping boxes.'''
ZONE='''Both images show the SAME RED person at the SAME instant. View 0 marks ONE proposed physical working-surface/site patch in YELLOW; View 1 is that person's torso/detail view.
Keep that ONE target fixed. target_supported means the yellow patch actually contains the proposed instrument working surface or operative site; F only for a clearly different object, U for occlusion/uncertainty. Do not judge sterility.
visual_close means the actor's body and THAT patch are physically very close with little intervening gap; projection overlap is insufficient and ambiguous depth requires U. This is not a measured distance.
back_faces means the actor's BACK faces that patch, rather than their chest. contact means direct actor body/hand contact with that surface/drape; hovering is not contact.
instrument_handling means the actor manipulates instruments/components at that SAME patch; object_belongs means the handled object visibly belongs to that workspace, not a phone/reader. Preserve identity and target binding.
F for contact/handling requires the relevant body parts visibly not doing it; hidden hands require U. Clothing distinguishes a covering surgical-style gown from ordinary scrubs, not a person's aseptic status.
Return the ONE supplied workspace once. If the actor is uncertain, all actor-to-target relations must be U. Keep the note at most 16 words.'''


def schema(job):
    if job['task']=='pair':return PAIR.schema(job)
    assert job['task']=='zone' and len(job['workspaces'])==1
    target=dict(type='object',additionalProperties=False,required=['workspace_id']+RELATIONS,properties=dict(workspace_id={'enum':[job['workspaces'][0]['id']]},**{k:TRUTH for k in RELATIONS}))
    return dict(type='object',additionalProperties=False,required=['actor_visible','clothing','targets','note'],properties=dict(actor_visible=TRUTH,clothing=PAIR.CLOTHING,targets=dict(type='array',minItems=1,maxItems=1,items=target),note=dict(type='string',maxLength=180)))


def images(job):return PAIR.images(job)


def validate(o,job):
    if job['task']=='pair':return PAIR.validate(o,job)
    jsonschema.validate(o,schema(job))
    if o['actor_visible']!='T' and any(o['targets'][0][k]!='U' for k in RELATIONS if k!='target_supported'):raise ValueError('Uncertain actor requires unknown actor relations')


def request_spec(job):
    if job['task']=='pair':
        spec=PAIR.request_spec(job);spec['system']=SYSTEM;spec['image_first']=True;return spec
    w=job['workspaces'][0]
    text=[f'View 0: RED actor {job["person"]} box {job["views"]["context"]["box"]}, t={job["t"]}s. YELLOW {w["id"]}: proposed {w["kind"]}, box {w["normalized_box"]}.',f'View 1: SAME RED actor {job["person"]}, box {job["views"]["torso"]["box"]}, t={job["t"]}s.']
    return dict(system=SYSTEM,prompt=ZONE,schema=schema(job),text=text,max_tokens=256,temperature=0,seed=2026,image_first=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
    try:
        import physical_probe_client
        physical_probe_client.run(root,sys.modules[__name__])
    except Exception as exc:(root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(exc)))+'\n');raise
