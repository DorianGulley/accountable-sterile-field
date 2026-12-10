"""Subset-only shared visual extraction. No gold labels enter model requests."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import urllib.request
import urllib.error

import jsonschema

TRUTH={'enum':['T','F','U']}
TARGET=dict(type='object',additionalProperties=False,required=['kind','box','sterile','visual_close','back_faces','contact','instrument_handling','object_belongs'],properties=dict(
    kind={'enum':['back_table','mayo_stand','patient_field','other_equipment','unclear']},
    box=dict(type='array',minItems=4,maxItems=4,items=dict(type='integer',minimum=0,maximum=1000)),
    **{k:TRUTH for k in ['sterile','visual_close','back_faces','contact','instrument_handling','object_belongs']}))
ZONE_SCHEMA=dict(type='object',additionalProperties=False,required=['actor_visible','clothing','targets','note'],properties=dict(
    actor_visible=TRUTH,clothing={'enum':['scrub_uniform','covering_gown','unclear']},
    targets=dict(type='array',minItems=0,maxItems=2,items=TARGET),note=dict(type='string',maxLength=180)))
SYSTEM='''Report physical visual evidence, not violation classes. T=clearly supported, F=clearly contradicted, U=uncertain/occluded.
Target identities come from colored corner brackets and supplied box coordinates, not tiny label OCR. Never assign a neighbor's hands to the target.
Blue clothing is not a sterile workspace. Do not infer contact, movement or orientation from box overlap or zone membership.
Proximity here means visibly very close with little intervening gap; it is not a calibrated measurement in feet. If depth or occlusion prevents judging it, use U.
Keep identity, physical target and observation time consistent. Return only the requested JSON; the note is at most 16 words.'''
ZONE_PROMPT='''Both views show the SAME person at the SAME instant. View 0 is wider context; view 1 is a torso/detail crop.
Identify up to TWO nearby designated workspaces, including one BEHIND the actor if relevant: instrument back table, Mayo stand, draped operative patient field. Include other equipment only to distinguish it. Never call a person's gown a workspace.
For each workspace give its tight SURFACE box [left,top,right,bottom] in VIEW 0 normalized to 0–1000. All predicates concern that SAME target.
sterile means a designated sterile workspace is visually supported (not anesthesia machinery or another person's clothing).
visual_close means the actor and that surface are visibly very close; back_faces means the actor's BACK faces that surface, not their chest.
contact means direct actor body/hand contact with the target surface/drape. instrument_handling means manipulating instruments/components at this workspace. object_belongs means the handled object visibly belongs to that field; personal readers/phones do not count. Hovering is not touch.
Use F for contact/handling only when the visible relevant body parts clearly do not do it. Hidden hands require U. clothing distinguishes a covering surgical-style gown from ordinary scrub clothing; color alone is insufficient.'''
PAIR_PROMPT='''The ordered images show the SAME RED actor A and BLUE actor B over time in a FIXED crop.
Report whether A actually moves PAST B, and whether B moves PAST A. Standing together, arm movement, or holding an object is not passing.
Give at least two support_frame_indices for the motion assessment, including when unknown. For each frame assess whether A's CHEST faces B's BACK and the reverse directional relation, plus visual_close. Face-to-face or back-to-back does not satisfy either front-to-back relation. Preserve U when orientation is not visible.'''


def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def pair_schema(job):
    frame=dict(type='object',additionalProperties=False,required=['frame_index','a_front_b_back','b_front_a_back','visual_close'],properties=dict(
        frame_index=dict(type='integer',minimum=0,maximum=len(job['frames'])-1),a_front_b_back=TRUTH,b_front_a_back=TRUTH,visual_close=TRUTH))
    return dict(type='object',additionalProperties=False,required=['a_passes_b','b_passes_a','support_frame_indices','frames','note'],properties=dict(
        a_passes_b=TRUTH,b_passes_a=TRUTH,support_frame_indices=dict(type='array',minItems=2,maxItems=len(job['frames']),uniqueItems=True,items=dict(type='integer',minimum=0,maximum=len(job['frames'])-1)),
        frames=dict(type='array',minItems=len(job['frames']),maxItems=len(job['frames']),items=frame),note=dict(type='string',maxLength=180)))


def validate(observation,job):
    jsonschema.validate(observation,ZONE_SCHEMA if job['task']=='zone' else pair_schema(job))
    if job['task']=='zone':
        for target in observation['targets']:
            b=target['box']
            if not (b[0]<b[2] and b[1]<b[3]):
                # A completely unknown relation may also be unlocalized. Keep
                # its raw geometry for audit; the readout must skip it.
                if any(target[k]!='U' for k in ['visual_close','back_faces','contact','instrument_handling','object_belongs']):
                    raise ValueError('Known workspace relations require a positive-area box')
        if observation['actor_visible']!='T' and observation['targets']:raise ValueError('Unknown actor cannot assert target relations')
    elif [x['frame_index'] for x in observation['frames']]!=list(range(len(job['frames']))):raise ValueError('Pair frames must be in the supplied order')


def request_spec(job):
    schema=ZONE_SCHEMA if job['task']=='zone' else pair_schema(job)
    prompt=ZONE_PROMPT if job['task']=='zone' else PAIR_PROMPT
    text=[]
    if job['task']=='zone':
        for i,k in enumerate(['context','torso']):text.append(f'View {i}; actor {job["person"]}; t={job["t"]} s; red actor box (0–1000): {job["views"][k]["box"]}')
    else:
        for i,f in enumerate(job['frames']):text.append(f'Frame {i}; t={f["t"]} s; red A={job["a"]} box {f["a_normalized"]}; blue B={job["b"]} box {f["b_normalized"]}')
    return dict(system=SYSTEM,prompt=prompt,schema=schema,text=text,max_tokens=512 if job['task']=='zone' else 640,temperature=0,seed=2026)


def images(job):
    return [dict(file='actor_assets/'+job['views'][k]['file'],sha256=job['views'][k]['sha256']) for k in ['context','torso']] if job['task']=='zone' else [f['image'] for f in job['frames']]


def prepare(root):
    import actor_contact_probe as P
    import multiclass_rules as R
    from PIL import Image,ImageDraw
    selection=json.load(open(root/'selection.json'));qids=[x['qid'] for x in selection['windows']]
    assert len(qids)<=20,'Subset-only guard'
    with (root/'kit/data/inputs_full_min0.4.pkl').open('rb') as f:windows=pickle.load(f)
    raw=root.parent/'temporal-focused-dev-001/raw';raw.mkdir(exist_ok=True)
    manifests=[];sources={}
    for item in selection['windows']:
        w=windows[item['qid']];ns=sorted({round(i*(w['N']-1)/4) for i in range(5)})
        manifests.append(dict(qid=item['qid'],session=w['session'],W=w['W'],ids=w['ids'],visible_ids=sorted(set(w['boxes'].P)),context=w['c3'],cohort=item['cohort'],frames=[dict(n=n,t=n/5) for n in ns]))
        for n in ns:sources[f"{w['session']}_axis4_{w['s0']+n:06d}.jpg"]=w['session']
    (root/'focused_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n')
    def fetch(item):
        name,session=item
        if not (raw/name).exists():subprocess.run(['gcloud','storage','cp',f'gs://bucket-surgery-students-qwen/frames/{session}/{name}',str(raw/name),'--quiet'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,env=dict(os.environ,CLOUDSDK_PYTHON=sys.executable))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(fetch,sources.items()))
    P.prepare(root,qids)
    data=json.load(open(root/'actor_inputs.json'));jobs=[]
    for item in data['frames']:
        w=windows[item['qid']];b=w['boxes'];b=b[(b.P==item['person'])&(b.frame_index==w['s0']+item['n'])].iloc[0]
        box=[float(b.x1),float(b.y1),float(b.x2),float(b.y2)];cx=(b.x1+b.x2)/2;cy=(b.y1+b.y2)/2;left=max(0,min(2304,round(cx-768)));top=max(0,min(1296,round(cy-432)))
        jobs.append(dict(item,id=f'{item["qid"]}|zone|{item["person"]}|{item["n"]}',task='zone',person_box=box,context_rect=[left,top,left+1536,top+864]))
    assets=root/'pair_assets';assets.mkdir(exist_ok=True)
    def mark(im,box,rect,color,label):
        x0,y0,x1,y1=rect;b=[(box[0]-x0)*512/(x1-x0),(box[1]-y0)*288/(y1-y0),(box[2]-x0)*512/(x1-x0),(box[3]-y0)*288/(y1-y0)];b=[max(1,min(v,m-2)) for v,m in zip(b,[512,288,512,288])];d=ImageDraw.Draw(im)
        for x,y,dx,dy in [(b[0],b[1],1,1),(b[2],b[1],-1,1),(b[0],b[3],1,-1),(b[2],b[3],-1,-1)]:d.line((x+dx*10,y,x,y,x,y+dy*10),fill=color,width=3)
        d.text((max(0,b[0]),max(0,b[1]-12)),label,fill='white',stroke_width=2,stroke_fill=color)
        return [round(v*1000/m) for v,m in zip(b,[512,288,512,288])]
    for m in manifests:
        w=windows[m['qid']];boxes=w['boxes'];tracks={p:{} for p in m['ids']}
        for f in m['frames']:
            for b in boxes[boxes.frame_index==w['s0']+f['n']].itertuples():
                if b.P in tracks:tracks[b.P][f['n']]=[float(b.x1),float(b.y1),float(b.x2),float(b.y2)]
        distances={}
        for a in m['ids']:
            for b in m['ids']:
                if a>=b:continue
                joint=sorted(tracks[a].keys()&tracks[b].keys())
                if len(joint)<3:continue
                distances[a,b]=min(R.box_gap(tracks[a][n],tracks[b][n])/max(1,min(tracks[a][n][3]-tracks[a][n][1],tracks[b][n][3]-tracks[b][n][1])) for n in joint)
        pairs=set()
        for p in m['ids']:
            nearest=sorted([(v,k) for k,v in distances.items() if p in k and v<=.35])[:2]
            pairs.update(k for v,k in nearest)
        for a,b in sorted(pairs):
            ns=sorted(tracks[a].keys()&tracks[b].keys());allboxes=[tracks[p][n] for p in [a,b] for n in ns];x0=min(z[0] for z in allboxes);x1=max(z[2] for z in allboxes);y0=min(z[1] for z in allboxes);y1=max(z[3] for z in allboxes)
            width=min(3840,max(1536,round(max(x1-x0+180,(y1-y0+160)*16/9))));height=round(width*9/16);left=max(0,min(3840-width,round((x0+x1-width)/2)));top=max(0,min(2160-height,round((y0+y1-height)/2)));rect=[left,top,left+width,top+height];frames=[]
            for n in ns:
                im=Image.open(raw/f"{w['session']}_axis4_{w['s0']+n:06d}.jpg").crop(rect).resize((512,288),Image.Resampling.LANCZOS)
                an=mark(im,tracks[a][n],rect,'red','A '+a);bn=mark(im,tracks[b][n],rect,'blue','B '+b);name=f'{m["qid"]}_{a}_{b}_{n:03d}.jpg';im.save(assets/name,quality=92)
                frames.append(dict(n=n,t=n/5,a_box=tracks[a][n],b_box=tracks[b][n],a_normalized=an,b_normalized=bn,image=dict(file='pair_assets/'+name,sha256=hashlib.sha256((assets/name).read_bytes()).hexdigest())))
            jobs.append(dict(id=f'{m["qid"]}|pair|{a}|{b}',task='pair',qid=m['qid'],a=a,b=b,frames=frames))
    assert len(jobs)<=1500,'Subset query cap'
    (root/'multiclass_inputs.json').write_text(json.dumps(dict(jobs=jobs),indent=2)+'\n')
    print('Prepared',len(manifests),'windows;',len(jobs),'queries;',sum(j['task']=='zone' for j in jobs),'zone;',sum(j['task']=='pair' for j in jobs),'pair')


def run(root):
    sys.path[:0]=[str(root),str(root/'arm_scripts')]
    import trial_visual_api as F
    c=json.load(open(root/'config.json'));data=json.load(open(root/'multiclass_inputs.json'));jobs=data['jobs']
    assert len(jobs)<=1500,'Subset-only query guard'
    out=root/'multiclass_evidence.jsonl';attempts=root/'multiclass_attempts.jsonl'
    def state(stage,**kw):
        p=root/'status.json.part';p.write_text(json.dumps(dict(stage=stage,**kw))+'\n');p.replace(root/'status.json')
    state('waiting_for_server')
    for i in range(240):
        try:
            with urllib.request.urlopen('http://localhost:8000/v1/models',timeout=4) as f:models=json.load(f)
            if c['model'] in [m['id'] for m in models['data']]:break
        except OSError:pass
        if i>3 and subprocess.run(['pgrep','-f','[v]llm serve'],stdout=subprocess.DEVNULL).returncode:raise RuntimeError('vLLM exited during startup')
        time.sleep(5)
    else:raise RuntimeError('Readiness timed out')
    previous=F.rows(out,repair=True)
    saved={r['id']:r for r in previous}
    if len(saved)!=len(previous) or set(saved)-{j['id'] for j in jobs}:raise ValueError('Duplicate or unexpected cached observation')
    F.rows(attempts,repair=True)
    state('inference_multiclass',cached=len(saved),expected=len(jobs))
    def work(job):
        spec=request_spec(job);fingerprint=sha(dict(job=job,spec=spec,model=c['model'],server=c['server_settings']))
        if job['id'] in saved:
            row=saved[job['id']]
            if row['signature']!=fingerprint or row['observation_sha256']!=sha(row['observation']):raise ValueError('Cache provenance mismatch')
            validate(row['observation'],job);return None,[]
        content=[]
        for text,v in zip(spec['text'],images(job)):
            path=root/v['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=v['sha256']:raise ValueError('Image checksum mismatch')
            content.extend([dict(type='text',text=text),dict(type='image_url',image_url=dict(url=path.as_uri()))])
        content.append(dict(type='text',text=spec['prompt']+'\nReturn this JSON schema: '+json.dumps(spec['schema'])))
        messages=[dict(role='system',content=spec['system']),dict(role='user',content=content)];logs=[]
        for attempt in range(2):
            payload=dict(model=c['model'],messages=messages,temperature=0,seed=2026,max_tokens=spec['max_tokens'],structured_outputs={'json':F.decoding_schema(spec['schema'])});start=time.time()
            try:
                req=urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=240) as f:response=json.load(f)
                choice=response['choices'][0];raw=choice['message']['content'];logs.append(dict(id=job['id'],attempt=attempt+1,raw=raw,finish=choice['finish_reason'],usage=response.get('usage'),seconds=time.time()-start))
                if choice['finish_reason']!='stop':raise ValueError('Truncated response')
                observation=json.loads(raw);validate(observation,job)
                return dict(id=job['id'],qid=job['qid'],n=job.get('n',-1),task=job['task'],signature=fingerprint,observation=observation,observation_sha256=sha(observation),worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),logs
            except Exception as exc:
                if not logs or logs[-1]['attempt']!=attempt+1:logs.append(dict(id=job['id'],attempt=attempt+1))
                detail=str(exc)
                if isinstance(exc,urllib.error.HTTPError):detail+=': '+exc.read().decode(errors='replace')[:1800]
                logs[-1]['error']=detail
                if isinstance(exc,urllib.error.HTTPError) and exc.code==400:return False,logs
                messages=messages[:2]+[dict(role='user',content='Validation issue: '+detail[:350]+'. Correct the format while preserving uncertainty.')]
        return False,logs
    failed=[];pending=list(jobs)
    for task in ['zone','pair']:
        job=next((j for j in pending if j['task']==task),None)
        if job is None:continue
        row,logs=work(job)
        for log in logs:F.append(attempts,log)
        if row:F.append(out,row)
        elif row is False:raise RuntimeError('Preflight failed: '+logs[-1].get('error','unknown'))
        pending.remove(job)
    with concurrent.futures.ThreadPoolExecutor(max_workers=c.get('workers',2)) as pool:
        for count,future in enumerate(concurrent.futures.as_completed([pool.submit(work,j) for j in pending]),1):
            row,logs=future.result()
            for log in logs:F.append(attempts,log)
            if row:F.append(out,row)
            elif row is False:failed.append(logs[-1]['id'])
            print('Multiclass completed',count,'/',len(pending),'failed',len(failed),flush=True)
    state('complete' if not failed else 'needs_review',failed=failed,completed=len(F.rows(out)),expected=len(jobs))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run']);parser.add_argument('root',type=Path);a=parser.parse_args();root=a.root.resolve()
    if a.mode=='prepare':prepare(root)
    else:
        try:run(root)
        except Exception as exc:(root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(exc)))+'\n');raise
