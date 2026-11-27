"""One object per request: verify only the yellow-outlined close-crop target."""
import argparse
import json
from pathlib import Path
import sys
import workspace_verifier as BASE
sha=BASE.sha
schema=BASE.schema
validate=BASE.validate
SYSTEM='''Report physical facts about ONE outlined object. T=clearly supported, F=clearly contradicted, U=uncertain. Never assign violation classes or invent a surface. Return JSON only.'''
PROMPT='''This single image shows ONE proposed object outlined in YELLOW. Identify only the outlined object, not another object outside it.
back_table/Mayo require a visible instrument WORK SURFACE; patient_field requires the operative patient field. A person/gown, vertical screen, anesthesia machinery, floor or ordinary room equipment is non_workspace.
The proposal is untrusted: non_workspace is a valid answer. Blue cloth alone does not establish a working surface.
matches_proposal=T only if your answer refers to the outlined object. sterile=T means visible evidence of a designated sterile instrument/operative field; U preserves uncertainty about that designation.
Only for a genuine working surface, return a tight box around its visible working SURFACE/instruments in this image, normalized to 0–1000, excluding people and hanging skirts. left<right and top<bottom. Otherwise return [0,0,0,0]. Keep the note at most 10 words.'''


def images(job):return [job['candidates'][0]['image']]


def request_spec(job):
    assert len(job['candidates'])==1
    return dict(system=SYSTEM,prompt=PROMPT,schema=schema(job),text=['Single close crop of candidate '+job['candidates'][0]['id']+'; assess only the yellow outline.'],max_tokens=192,temperature=0,seed=2026)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
    try:
        import multiclass_client
        multiclass_client.run(root,sys.modules[__name__])
    except Exception as exc:
        (root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(exc)))+'\n');raise
