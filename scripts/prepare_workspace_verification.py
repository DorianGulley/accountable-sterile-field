"""Prepare close-crop checks of all parent workspace proposals, without gold."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image,ImageDraw
from prepare_grounded_subset import marker,relative_image


def prepare(parent,root):
    inputs=json.loads((parent/'multiclass_inputs.json').read_text())['jobs'];byid={j['id']:j for j in inputs};rows=[json.loads(s) for s in (parent/'results/multiclass_evidence.jsonl').read_text().splitlines() if s.strip()]
    assert len(rows)==len(inputs) and {r['id'] for r in rows}==set(byid)
    sources=json.loads((parent/'frame_sources.json').read_text());jobs=[]
    for row in rows:
        j=byid[row['id']];targets=row['observation']['targets']
        if not targets:continue
        rect=j['rect'];context=Image.open(parent/j['image']['file']);draw=ImageDraw.Draw(context);raw=Image.open(parent/sources[f'{j["qid"]}|{j["n"]}']);candidates=[]
        for k,t in enumerate(targets):
            b=t['box'];global_box=[rect[0]+b[0]*2.048,rect[1]+b[1]*1.152,rect[0]+b[2]*2.048,rect[1]+b[3]*1.152]
            draw.rectangle([b[0]*.512,b[1]*.288,b[2]*.512,b[3]*.288],outline=['yellow','cyan','lime','magenta'][k],width=2);draw.text((b[0]*.512,b[1]*.288),'C'+str(k),fill='white',stroke_width=2,stroke_fill='black')
            size=min(2048,max(384,round(max(global_box[2]-global_box[0],global_box[3]-global_box[1])*1.1)));left=max(0,min(3840-size,round((global_box[0]+global_box[2]-size)/2)));top=max(0,min(2160-size,round((global_box[1]+global_box[3]-size)/2)));crop=[left,top,left+size,top+size]
            detail=raw.crop(crop).resize((384,384),Image.Resampling.LANCZOS);marker(detail,global_box,crop,'yellow','C'+str(k),False)
            name=f'{j["qid"]}_{row["id"].split("|")[-1]}_{k}.jpg';image=relative_image(detail,root,Path('proposal_assets')/name)
            candidates.append(dict(id='C'+str(k),source_proposal_id=row['id']+':'+str(k),source_box=global_box,crop_rect=crop,image=image))
        image=relative_image(context,root,Path('proposal_assets')/f'{j["qid"]}_{row["id"].split("|")[-1]}_context.jpg')
        jobs.append(dict(id=row['id'].replace('|workspace|','|verify_workspace|'),qid=j['qid'],task='workspace',n=j['n'],t=j['t'],candidates=candidates,context=image,parent_observation_sha256=row['observation_sha256']))
    assert len(jobs)<=80
    (root/'multiclass_inputs.json').write_text(json.dumps(dict(jobs=jobs),indent=2)+'\n')
    (root/'parent_provenance.json').write_text(json.dumps(dict(parent=str(parent),evidence_sha256=hashlib.sha256((parent/'results/multiclass_evidence.jsonl').read_bytes()).hexdigest(),parent_inputs_sha256=hashlib.sha256((parent/'multiclass_inputs.json').read_bytes()).hexdigest(),selection='All proposals, no class labels or actor selection'),indent=2)+'\n')
    print('Verification jobs:',len(jobs),'proposals:',sum(len(j['candidates']) for j in jobs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('root',type=Path);a=p.parse_args();prepare(a.parent.resolve(),a.root.resolve())
