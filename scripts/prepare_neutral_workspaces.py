"""Prepare class-independent overlapping search views and two input controls."""
import argparse,json,shutil
from pathlib import Path
from PIL import Image
from prepare_grounded_subset import relative_image


def prepare(parent,atomic,root):
    manifests=json.loads((parent/'focused_manifest.json').read_text());qids={m['qid'] for m in manifests if m['cohort']!='confirmation'};sources=json.loads((parent/'frame_sources.json').read_text());base=json.loads((parent/'base_inputs.json').read_text())['jobs'];jobs=[]
    for role,name in [('instrument_trays','q0623_3_3.jpg'),('floor','q0623_3_2.jpg')]:
        im=Image.open(atomic/'proposal_assets'/name);image=relative_image(im,root,Path('search_assets')/('control_'+name));jobs.append(dict(id='__control__|'+role,qid='__control__',task='workspace',n=0,image=image,control=True))
    for m in manifests:
        if m['qid'] not in qids:continue
        n=m['frames'][len(m['frames'])//2]['n']
        for tile,(left,top) in enumerate([(0,0),(1792,0),(0,1008),(1792,1008)]):
            rect=[left,top,left+2048,top+1152];im=Image.open(parent/sources[f'{m["qid"]}|{n}']).crop(rect).resize((512,288),Image.Resampling.LANCZOS);image=relative_image(im,root,Path('search_assets')/f'{m["qid"]}_neutral_tile_{tile}.jpg');jobs.append(dict(id=f'{m["qid"]}|neutral_tile|{tile}',qid=m['qid'],task='workspace',n=n,t=n/5,rect=rect,image=image,view='unmarked_room_tile'))
    seen=set()
    for j in base:
        if j['task']!='zone' or j['qid'] not in qids or j['n']!=7:continue
        key=(j['qid'],tuple(j['context_rect']))
        if key in seen:continue
        seen.add(key);im=Image.open(parent/sources[f'{j["qid"]}|{j["n"]}']).crop(j['context_rect']).resize((512,288),Image.Resampling.LANCZOS);image=relative_image(im,root,Path('search_assets')/f'{j["qid"]}_{j["person"]}_context.jpg');jobs.append(dict(id=f'{j["qid"]}|neutral_context|{j["person"]}',qid=j['qid'],task='workspace',n=j['n'],t=j['t'],rect=j['context_rect'],image=image,view='unmarked_actor_neighborhood'))
    assert len(qids)<=10 and len(jobs)<=150
    (root/'all_inputs.json').write_text(json.dumps(dict(jobs=jobs),indent=2)+'\n');(root/'multiclass_inputs.json').write_text(json.dumps(dict(jobs=[j for j in jobs if j.get('control')]),indent=2)+'\n')
    print('Neutral search jobs',len(jobs),'scenes',len(qids))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('atomic',type=Path);p.add_argument('root',type=Path);a=p.parse_args();prepare(a.parent.resolve(),a.atomic.resolve(),a.root.resolve())
