"""Prepare a bounded shared-workspace trial without using evaluation labels."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import statistics
from PIL import Image,ImageDraw
import multiclass_probe as OLD
import multiclass_rules as R


def save(im,path):
    path.parent.mkdir(exist_ok=True,parents=True);im.save(path,quality=92)
    return dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def relative_image(im,root,path):
    meta=save(im,root/path);meta['file']=str(path);return meta


def marker(im,box,rect,color,label,corners=True):
    x0,y0,x1,y1=rect;w,h=im.size
    b=[max(1,min(v,m-2)) for v,m in zip([(box[0]-x0)*w/(x1-x0),(box[1]-y0)*h/(y1-y0),(box[2]-x0)*w/(x1-x0),(box[3]-y0)*h/(y1-y0)],[w,h,w,h])]
    d=ImageDraw.Draw(im)
    if corners:
        for x,y,dx,dy in [(b[0],b[1],1,1),(b[2],b[1],-1,1),(b[0],b[3],1,-1),(b[2],b[3],-1,-1)]:d.line((x+dx*10,y,x,y,x,y+dy*10),fill=color,width=3)
    else:d.rectangle(b,outline=color,width=2)
    d.text((max(0,b[0]),max(0,b[1]-12)),label,fill='white',stroke_width=2,stroke_fill='black')
    return [round(v*1000/m) for v,m in zip(b,[w,h,w,h])]


def motion_frame_indices(frames):
    def distance(f):
        return R.box_gap(f['a_box'],f['b_box'])/max(1,min(f['a_box'][3]-f['a_box'][1],f['b_box'][3]-f['b_box'][1]))
    anchor=min(range(1,len(frames)-1),key=lambda i:distance(frames[i]))
    return [0,anchor,len(frames)-1]


def prepare_workspace(root,cohort):
    # Existing renderer supplies only image crops and tracker geometry.
    if not (root/'base_inputs.json').exists():
        OLD.prepare(root)
        shutil.copy(root/'multiclass_inputs.json',root/'base_inputs.json')
    ms=json.loads((root/'focused_manifest.json').read_text());assert len(ms)<=20
    ws=pickle.load(open(root/'kit/data/inputs_full_min0.4.pkl','rb'))
    raw_source=root.parent/'temporal-focused-dev-001/raw';(root/'raw').mkdir(exist_ok=True)
    sources={};jobs=[]
    for m in ms:
        if m['cohort']!=cohort:continue
        for f in m['frames']:
            name=f"{m['session']}_axis4_{ws[m['qid']]['s0']+f['n']:06d}.jpg";dst=root/'raw'/name
            if not dst.exists():
                try:os.link(raw_source/name,dst)
                except OSError:shutil.copy(raw_source/name,dst)
            sources[f'{m["qid"]}|{f["n"]}']=str(Path('raw')/name)
        n=m['frames'][len(m['frames'])//2]['n'];im=Image.open(root/sources[f'{m["qid"]}|{n}'])
        for tile,(left,top) in enumerate([(0,0),(1792,0),(0,1008),(1792,1008)]):
            rect=[left,top,left+2048,top+1152];view=im.crop(rect).resize((512,288),Image.Resampling.LANCZOS);d=ImageDraw.Draw(view)
            for frac in [.25,.5,.75]:
                x=round(512*frac);y=round(288*frac);d.line((x,0,x,288),fill='#777777',width=1);d.line((0,y,512,y),fill='#777777',width=1)
                d.text((x+2,1),str(round(frac*1000)),fill='white',stroke_width=1,stroke_fill='black');d.text((1,y+2),str(round(frac*1000)),fill='white',stroke_width=1,stroke_fill='black')
            image=relative_image(view,root,Path('workspace_assets')/f'{m["qid"]}_{tile}.jpg')
            jobs.append(dict(id=f'{m["qid"]}|workspace|{tile}',qid=m['qid'],task='workspace',n=n,t=n/5,rect=rect,image=image))
    previous=json.loads((root/'frame_sources.json').read_text()) if (root/'frame_sources.json').exists() else {}
    previous.update(sources);(root/'frame_sources.json').write_text(json.dumps(previous,indent=2)+'\n')
    oldjobs=json.loads((root/'multiclass_inputs.json').read_text())['jobs'] if (root/'workspace_nodes.json').exists() else []
    oldjobs=[j for j in oldjobs if j['qid'] not in {m['qid'] for m in ms if m['cohort']==cohort}]
    (root/'multiclass_inputs.json').write_text(json.dumps(dict(jobs=oldjobs+jobs),indent=2)+'\n')
    print('Prepared workspace queries:',len(jobs))


def merged_nodes(jobs,rows):
    byid={j['id']:j for j in jobs if j['task']=='workspace'};nodes={}
    for row in rows:
        if row['task']!='workspace':continue
        j=byid[row['id']];rect=j['rect'];tracks=nodes.setdefault(j['qid'],[])
        for index,t in enumerate(row['observation']['targets']):
            b=t['box'];box=[rect[0]+b[0]*2.048,rect[1]+b[1]*1.152,rect[0]+b[2]*2.048,rect[1]+b[3]*1.152]
            match=None
            for track in tracks:
                if track['kind']!=t['kind']:continue
                a=track['detections'][0]['box'];inter=max(0,min(a[2],box[2])-max(a[0],box[0]))*max(0,min(a[3],box[3])-max(a[1],box[1]));area=lambda z:max(1,(z[2]-z[0])*(z[3]-z[1]))
                if R.iou(a,box)>=.25 or inter/min(area(a),area(box))>=.6:match=track;break
            if match is None:match=dict(id='W'+str(len(tracks)),kind=t['kind'],detections=[]);tracks.append(match)
            match['detections'].append(dict(box=box,sterile=t['sterile'],edge=min(b)<15 or max(b)>985,id=row['id']+':'+str(index)))
    for tracks in nodes.values():
        for track in tracks:
            preferred=[x for x in track['detections'] if not x['edge']] or track['detections']
            track['box']=[statistics.median(x['box'][i] for x in preferred) for i in range(4)]
            known={x['sterile'] for x in track['detections'] if x['sterile']!='U'};track['sterile']=next(iter(known)) if len(known)==1 else 'U'
    return nodes


def prepare_relations(root,cohort):
    oldjobs=json.loads((root/'multiclass_inputs.json').read_text())['jobs'];rows=[json.loads(s) for s in (root/'results/multiclass_evidence.jsonl').read_text().splitlines() if s.strip()]
    workspace_jobs=[j for j in oldjobs if j['task']=='workspace'];assert {j['id'] for j in workspace_jobs}<={r['id'] for r in rows},'Workspace extraction incomplete'
    protocol=json.loads((root/'protocol.json').read_text())
    verification=Path(protocol['workspace_verification_run'])
    audit=json.loads((verification/'physical_audit.json').read_text())
    assert audit['approved_for_development'] and not audit['manual_node_edits'],'Physical node audit must pass without manual node edits'
    assert audit['node_file'] in ['verified_nodes.json','workspace_rois.json']
    node_file=verification/audit['node_file']
    assert audit['nodes_sha256']==hashlib.sha256(node_file.read_bytes()).hexdigest()
    nodes=json.loads(node_file.read_text());ms=json.loads((root/'focused_manifest.json').read_text());sources=json.loads((root/'frame_sources.json').read_text());base=json.loads((root/'base_inputs.json').read_text())['jobs'];jobs=list(oldjobs)
    qids={m['qid'] for m in ms if m['cohort']==cohort}
    if cohort=='development':qids.update(protocol.get('development_joint_diagnostic_qids',[]))
    pair_only=set(protocol.get('development_pair_only_qids',[])) if cohort=='development' else set()
    for m in ms:
        if m['qid'] in qids:m['workspace_nodes']=nodes.get(m['qid'],[])
    coverage={q:dict(workspace_nodes=len(nodes.get(q,[])),baseline_fallback_without_zone_evidence=not bool(nodes.get(q))) for q in sorted(qids)}
    (root/'workspace_coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    for j in base:
        if j['qid'] not in qids and not(j['task']=='pair' and j['qid'] in pair_only):continue
        if j['task']=='zone':
            if not nodes.get(j['qid']):continue
            p=j['person_box'];selected=sorted(nodes[j['qid']],key=lambda x:R.box_gap(p,x['box']))[:2]
            boxes=[p]+[n['box'] for n in selected];x0=min(b[0] for b in boxes);y0=min(b[1] for b in boxes);x1=max(b[2] for b in boxes);y1=max(b[3] for b in boxes)
            width=min(3840,max(1536,math.ceil(max(x1-x0+120,(y1-y0+120)*16/9))));height=round(width*9/16);left=max(0,min(3840-width,round((x0+x1-width)/2)));top=max(0,min(2160-height,round((y0+y1-height)/2)));rect=[left,top,left+width,top+height]
            im=Image.open(root/sources[f'{j["qid"]}|{j["n"]}']).crop(rect).resize((512,288),Image.Resampling.LANCZOS);pn=marker(im,p,rect,'red',j['person']);targets=[]
            for n,color in zip(selected,['yellow','lime']):
                normalized=marker(im,n['box'],rect,color,n['id'],False);targets.append(dict(id=n['id'],kind=n['kind'],box=n['box'],sterile=n['sterile'],normalized_box=normalized,color=color))
            context=relative_image(im,root,Path('grounded_assets')/f'{j["qid"]}_{j["person"]}_{j["n"]}_context.jpg');context['box']=pn
            torso=dict(j['views']['torso']);torso['file']='actor_assets/'+torso['file']
            jobs.append(dict(j,id=j['id'].replace('|zone|','|grounded_zone|'),views=dict(context=context,torso=torso),context_rect=rect,workspaces=targets))
        else:
            indices=motion_frame_indices(j['frames']);assert len(set(indices))==3
            frames=[j['frames'][i] for i in indices];closest=min(frames,key=lambda f:R.box_gap(f['a_box'],f['b_box']));details=[]
            for actor,person,key,color in [('A',j['a'],'a_box','red'),('B',j['b'],'b_box','blue')]:
                b=closest[key];size=min(1600,max(512,round(max((b[3]-b[1])*.7,(b[2]-b[0])*1.3))));left=max(0,min(3840-size,round((b[0]+b[2]-size)/2)));top=max(0,min(2160-size,round(b[1]-30)));rect=[left,top,left+size,top+size]
                im=Image.open(root/sources[f'{j["qid"]}|{closest["n"]}']).crop(rect).resize((384,384),Image.Resampling.LANCZOS);box=marker(im,b,rect,color,actor+' '+person);image=relative_image(im,root,Path('grounded_assets')/f'{j["qid"]}_{j["a"]}_{j["b"]}_{actor}_detail.jpg');details.append(dict(actor=actor,person=person,t=closest['t'],box=box,image=image))
            jobs.append(dict(j,id=j['id'].replace('|pair|','|detail_pair|'),frames=frames,details=details))
    assert len(jobs)<=1500
    assert len({j['id'] for j in jobs})==len(jobs),'Do not prepare relations twice'
    (root/'multiclass_inputs.json').write_text(json.dumps(dict(jobs=jobs),indent=2)+'\n');(root/'workspace_nodes.json').write_text(json.dumps(nodes,indent=2)+'\n');(root/'focused_manifest.json').write_text(json.dumps(ms,indent=2)+'\n')
    print('Expanded queries:',len(jobs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['workspace','relations']);p.add_argument('root',type=Path);p.add_argument('--cohort',default='development',choices=['development','confirmation']);a=p.parse_args()
    (prepare_workspace if a.mode=='workspace' else prepare_relations)(a.root.resolve(),a.cohort)
