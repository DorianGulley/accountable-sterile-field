"""Prepare atomic actor/region and pair queries from fallible neutral candidates."""
import argparse,hashlib,json,math,shutil
from pathlib import Path
from PIL import Image
from prepare_grounded_subset import marker,relative_image,motion_frame_indices
import multiclass_rules as R


def copied_image(source,root,relative):
    dst=root/relative;dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():shutil.copy(source,dst)
    return dict(file=str(relative),sha256=hashlib.sha256(dst.read_bytes()).hexdigest())


def prepare(parent,grounding,root,cohort='development'):
    audit=json.loads((grounding/'candidate_audit.json').read_text());assert audit['approved_for_controlled_development'] and not audit['manual_node_edits']
    assert audit['nodes_sha256']==hashlib.sha256((grounding/'workspace_rois.json').read_bytes()).hexdigest()
    nodes=json.loads((grounding/'workspace_rois.json').read_text());manifests=json.loads((parent/'focused_manifest.json').read_text());sources=json.loads((parent/'frame_sources.json').read_text());base=json.loads((parent/'base_inputs.json').read_text())['jobs']
    qids={m['qid'] for m in manifests if m['cohort']!='confirmation'} if cohort=='development' else {m['qid'] for m in manifests if m['cohort']=='confirmation'}
    assert len(manifests)<=20
    for m in manifests:
        if m['qid'] in qids:m['workspace_nodes']=nodes.get(m['qid'],[])
    jobs=[];coverage={q:dict(nodes=len(nodes.get(q,[])),missing_nodes_baseline_fallback=not bool(nodes.get(q))) for q in sorted(qids)}
    for j in base:
        if j['qid'] not in qids:continue
        if j['task']=='zone':
            eligible=[n for n in nodes.get(j['qid'],[]) if n['sterile']=='T']
            if not eligible:continue
            p=j['person_box'];selected=sorted(eligible,key=lambda n:R.box_gap(p,n['box']))[:2]
            torso=copied_image(parent/'actor_assets'/j['views']['torso']['file'],root,Path('physical_assets')/j['views']['torso']['file']);torso['box']=j['views']['torso']['box']
            for node in selected:
                b=node['box'];x0=min(p[0],b[0]);y0=min(p[1],b[1]);x1=max(p[2],b[2]);y1=max(p[3],b[3]);width=min(3840,max(1536,math.ceil(max(x1-x0+120,(y1-y0+120)*16/9))));height=round(width*9/16);left=max(0,min(3840-width,round((x0+x1-width)/2)));top=max(0,min(2160-height,round((y0+y1-height)/2)));rect=[left,top,left+width,top+height]
                im=Image.open(parent/sources[f'{j["qid"]}|{j["n"]}']).crop(rect).resize((512,288),Image.Resampling.LANCZOS);pn=marker(im,p,rect,'red',j['person']);wn=marker(im,b,rect,'yellow',node['id'],False);context=relative_image(im,root,Path('physical_assets')/f'{j["qid"]}_{j["person"]}_{j["n"]}_{node["id"]}.jpg');context['box']=pn
                workspace=dict(id=node['id'],kind=node['kind'],box=node['box'],sterile=node['sterile'],normalized_box=wn,color='yellow')
                jobs.append(dict(id=f'{j["qid"]}|physical_zone|{j["person"]}|{j["n"]}|{node["id"]}',qid=j['qid'],task='zone',person=j['person'],n=j['n'],t=j['t'],person_box=p,context_rect=rect,workspaces=[workspace],views=dict(context=context,torso=torso)))
        else:
            frames=[]
            for index in motion_frame_indices(j['frames']):
                f=dict(j['frames'][index]);f['image']=copied_image(parent/f['image']['file'],root,Path('physical_assets')/Path(f['image']['file']).name);frames.append(f)
            def gap(f):return R.box_gap(f['a_box'],f['b_box'])/max(1,min(f['a_box'][3]-f['a_box'][1],f['b_box'][3]-f['b_box'][1]))
            closest=min(frames,key=gap);details=[]
            for actor,person,key,color in [('A',j['a'],'a_box','red'),('B',j['b'],'b_box','blue')]:
                b=closest[key];size=min(1600,max(512,round(max((b[3]-b[1])*.7,(b[2]-b[0])*1.3))));left=max(0,min(3840-size,round((b[0]+b[2]-size)/2)));top=max(0,min(2160-size,round(b[1]-30)));rect=[left,top,left+size,top+size];im=Image.open(parent/sources[f'{j["qid"]}|{closest["n"]}']).crop(rect).resize((384,384),Image.Resampling.LANCZOS);box=marker(im,b,rect,color,actor+' '+person);image=relative_image(im,root,Path('physical_assets')/f'{j["qid"]}_{j["a"]}_{j["b"]}_{actor}_detail.jpg');details.append(dict(actor=actor,person=person,t=closest['t'],box=box,image=image))
            jobs.append(dict(id=f'{j["qid"]}|physical_pair|{j["a"]}|{j["b"]}',qid=j['qid'],task='pair',a=j['a'],b=j['b'],frames=frames,details=details))
    assert len(jobs)<=1500 and len({j['id'] for j in jobs})==len(jobs)
    (root/'multiclass_inputs.json').write_text(json.dumps(dict(jobs=jobs),indent=2)+'\n');(root/'focused_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n');(root/'workspace_nodes.json').write_text(json.dumps(nodes,indent=2)+'\n');(root/'workspace_coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    print('Prepared',len(qids),'scenes;',len(jobs),'physical queries;',sum(j['task']=='zone' for j in jobs),'atomic zone;',sum(j['task']=='pair' for j in jobs),'pair')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('grounding',type=Path);p.add_argument('root',type=Path);p.add_argument('--cohort',default='development',choices=['development','confirmation']);a=p.parse_args();prepare(a.parent.resolve(),a.grounding.resolve(),a.root.resolve(),a.cohort)
