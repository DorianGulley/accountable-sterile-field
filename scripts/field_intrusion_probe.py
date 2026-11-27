#!/usr/bin/env python3
"""Development-only physical-state probe: field intrusion differs from surface touch."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import urllib.request
import urllib.error
import jsonschema

SYSTEM='''Observe physical facts, not violation classes. The first image is a full-room anchor, then numbered timestamped views.
Boxes label people. Assess only the requested subject and one clearly identified draped instrument/patient field.
A sterile field includes the space directly over its draped workspace. A hand/forearm can be INSIDE this field while the person's torso stays outside.
This is a STATE: an intrusion already present in the first view still counts; no new movement inside the clip is required.
Distinguish field intrusion from actual physical touch. A hand hovering over the workspace can have intrusion T and touch U/F.
Routine work by sterile staff may have intrusion T; report the physical state without deciding whether it is a violation.
T means clearly visible evidence; F means clearly visible contradiction; U means occluded, unidentified, or geometrically uncertain.
2D box/image overlap alone cannot prove 3D intrusion or touch. Trace the subject's arm/hand, not a neighboring person's.
Literal zone context gives position only and does not prove an action. Blue clothing alone is not a sterile field.
Return ordered JSON arrays: intrusion[i] and touch[i] each describe numbered frame i with a T/F/U string. Never use F to fill missing information.
Use U for subject states in views without a subject box. Keep the note to one sentence of at most 20 words.'''

def schema(n):
    props=dict(field={'enum':['instrument_table','patient_drape','mayo_stand','other','unknown']},
        sterile={'enum':['T','F','U']},intrusion={'type':'array','minItems':n,'maxItems':n,'items':{'enum':['T','F','U']}},
        touch={'type':'array','minItems':n,'maxItems':n,'items':{'enum':['T','F','U']}},note={'type':'string','maxLength':160})
    return dict(type='object',additionalProperties=False,required=list(props),properties=props)


def validate_observation(obj,m,person):
    jsonschema.validate(obj,schema(len(m['frames'])))
    if obj['field']=='unknown' and (obj['sterile']!='U' or any(v!='U' for k in ['intrusion','touch'] for v in obj[k])):
        raise ValueError('Unknown target field requires sterile=U and all states U')
    for i,frame in enumerate(m['frames']):
        if not frame['crops'][person]['box_present'] and (obj['intrusion'][i]!='U' or obj['touch'][i]!='U'):
            raise ValueError(f'Frame {i}: unboxed subject must be U')
        if obj['touch'][i]=='T' and obj['intrusion'][i]=='F':
            raise ValueError(f'Frame {i}: physical contact contradicts no field intrusion; preserve U for uncertain geometry')


def prepare(root,qids):
    from PIL import Image,ImageDraw,ImageFont
    manifests={m['qid']:m for m in json.load(open(root/'focused_manifest.json'))}
    with (root/'kit/data/inputs_full_min0.4.pkl').open('rb') as f:windows=pickle.load(f)
    dest=root;assets=root/'torso_assets';assets.mkdir(parents=True,exist_ok=True)
    raw=root.parent/'temporal-focused-dev-001/raw';font=ImageFont.truetype(str(root/'kit/fonts/DejaVuSans-Bold.ttf'),13);mapping={}
    for q in qids:
        m=manifests[q];w=windows[q];mapping[q]={}
        for person in m['visible_ids']:
            names=[]
            for frame in m['frames']:
                bs=w['boxes'][w['boxes'].frame_index==w['s0']+frame['n']];own=bs[bs.P==person]
                if own.empty:
                    allown=w['boxes'][w['boxes'].P==person]
                    own=allown.iloc[[abs(allown.frame_index-w['s0']-frame['n']).argmin()]]
                b=own.iloc[0];cx=(b.x1+b.x2)/2;cy=(b.y1+b.y2)/2
                left=max(0,min(3840-512,round(cx-256)));top=max(0,min(2160-512,round(cy-256)))
                im=Image.open(raw/f"{w['session']}_axis4_{w['s0']+frame['n']:06d}.jpg").crop((left,top,left+512,top+512)).resize((384,384),Image.Resampling.LANCZOS)
                d=ImageDraw.Draw(im)
                for a in bs.itertuples():
                    x,y,xx,yy=[(v-off)*.75 for v,off in [(a.x1,left),(a.y1,top),(a.x2,left),(a.y2,top)]]
                    if xx<0 or x>384 or yy<0 or y>384:continue
                    d.rectangle((x,y,xx,yy),outline='yellow',width=2);d.text((max(0,x),max(0,y-15)),a.P,font=font,fill='black',stroke_width=2,stroke_fill='yellow')
                name=f'{q}_{person}_{frame["n"]:03d}.jpg';im.save(assets/name,quality=92);names.append(name)
            mapping[q][person]=names
    (root/'field_intrusion_probe.json').write_text(json.dumps(dict(mapping=mapping,method='explicit-per-frame-arrays-v1'),indent=2)+'\n')
    (dest/'protocol.json').write_text(json.dumps(dict(qids=qids,selection='All annotated people in diagnostic clip; no gold-based person filtering',arms=['overview','focused','torso'],images=7,pixels_per_image=147456,torso_crop_original=[512,512],torso_output=[384,384],criterion='Physical intrusion state, including static arm extension over field; surface contact is separate. No automatic violation inference from context alone.',caveat='Development diagnostic; requires clean-window validation before a full run'),indent=2)+'\n')
    print('Prepared',sum(len(v) for v in mapping.values()),'people')


def run(root):
    sys.path[:0]=[str(root),str(root/'arm_scripts')]
    import trial_visual_api as F
    c=json.load(open(root/'config.json'));ms={m['qid']:m for m in json.load(open(root/'focused_manifest.json'))}
    dest=root;mapping=json.load(open(root/'field_intrusion_probe.json'))['mapping'];out=root/'field_intrusion_evidence.jsonl';logs=root/'field_intrusion_attempts.jsonl'
    from evidence_c4 import durable_write
    def state(stage,**extra):durable_write(root/'status.json',(json.dumps(dict(stage=stage,**extra))+'\n').encode())
    state('waiting_for_server')
    import subprocess
    for i in range(240):
        try:
            with urllib.request.urlopen('http://localhost:8000/v1/models',timeout=5) as f:models=json.load(f)
            if c['model'] in [m['id'] for m in models['data']]:break
        except OSError:pass
        if i>3 and subprocess.run(['pgrep','-f','[v]llm serve'],stdout=subprocess.DEVNULL).returncode:raise RuntimeError('vLLM exited during startup')
        time.sleep(5)
    else:raise RuntimeError('Server readiness timed out')
    saved={r['id']:r for r in F.rows(out,repair=True)};jobs=[]
    for q,people in mapping.items():
        for person,names in people.items():
            for arm in ['overview','focused','torso']:
                key='|'.join([q,person,arm])
                jobs.append((q,person,names,arm,key))
    def work(job):
        q,p,names,arm,key=job;m=ms[q]
        messages=F.messages(root,m,p,'zone','overview' if arm=='overview' else 'focused')
        messages[0]['content']=SYSTEM
        messages[1]['content'][-1]['text']='Subject: '+p+'. Report sterile-field intrusion and physical touch separately.\nLiteral zone context:\n'+'\n'.join(m['context'].values())
        if arm=='torso':
            images=[x for x in messages[1]['content'] if x['type']=='image_url']
            for item,name in zip(images[1:],names):item['image_url']['url']=(root/'torso_assets'/name).as_uri()
        sch=schema(len(m['frames']))
        messages[1]['content'][-1]['text'] += '\nReturn JSON matching this schema. intrusion[i] means a body part occupies space over/inside the field at frame i; touch[i] means visible physical contact at that frame. Unknown field requires sterile=U and all states U.\n'+json.dumps(sch)
        body=dict(model=c['model'],messages=messages,temperature=0,seed=2026,max_tokens=320,structured_outputs={'json':F.decoding_schema(sch)})
        content=[]
        for message in messages:
            v=json.loads(json.dumps(message))
            if isinstance(v['content'],list):
                for item in v['content']:
                    if item['type']=='image_url':
                        from urllib.parse import urlparse,unquote
                        path=Path(unquote(urlparse(item['image_url']['url']).path));item['image_url']['url']='sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()
            content.append(v)
        signature=F.sha(dict(messages=content,schema=sch,decoding_schema=body['structured_outputs']['json'],model=c['model'],server=c['server_settings'],probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        if key in saved:
            row=saved[key]
            if row['signature']!=signature or row['observation_sha256']!=F.sha(row['observation']):raise ValueError('Cached query provenance/checksum mismatch: '+key)
            validate_observation(row['observation'],m,p)
            return dict(row,_from_cache=True),[]
        errors=[]
        for attempt in range(2):
            started=time.time()
            try:
                req=urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=180) as f:res=json.load(f)
                choice=res['choices'][0];raw=choice['message']['content'];entry=dict(id=key,attempt=attempt+1,raw=raw,finish=choice['finish_reason'],usage=res.get('usage'),seconds=time.time()-started)
                errors.append(entry)
                if choice['finish_reason']!='stop':raise ValueError('Truncated response')
                obj=json.loads(raw);validate_observation(obj,m,p)
                return dict(id=key,qid=q,person=p,arm=arm,signature=signature,observation=obj,observation_sha256=F.sha(obj)),errors
            except Exception as exc:
                detail=str(exc)
                if isinstance(exc,urllib.error.HTTPError):detail+=': '+exc.read().decode(errors='replace')[:1800]
                if not errors or errors[-1]['attempt']!=attempt+1:errors.append(dict(id=key,attempt=attempt+1))
                errors[-1]['error']=detail[:2200]
                if isinstance(exc,urllib.error.HTTPError) and exc.code==400:return None,errors
                body['messages']=messages+[dict(role='user',content='Validation failed: '+detail[:400]+'. Correct the format while preserving uncertainty.')]
        return None,errors
    # Probe the backend with one request before queuing every person/arm.
    state('inference_field_intrusion',cached=len(saved),remaining=len(jobs))
    failed=[]
    if jobs:
        first=jobs.pop(0);result,entries=work(first)
        for entry in entries:F.append(logs,entry)
        if result:
            if not result.get('_from_cache'):F.append(out,result)
        elif any('HTTP Error 400' in e.get('error','') for e in entries):raise RuntimeError(entries[-1]['error'])
        else:failed.append(first[-1])
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(work,j) for j in jobs]
        for i,future in enumerate(concurrent.futures.as_completed(futures),1):
            result,entries=future.result()
            for entry in entries:F.append(logs,entry)
            if result:
                if not result.get('_from_cache'):F.append(out,result)
            else:failed.append(entries[-1]['id'])
            print('Probe completed',i,'/',len(jobs),'failed',len(failed),flush=True)
    state('complete' if not failed else 'needs_review',failed=failed,completed=len(F.rows(out)),expected=3*sum(len(p) for p in mapping.values()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path);p.add_argument('--qids',nargs='+',default=['q0006']);a=p.parse_args()
    if a.mode=='prepare':prepare(a.root.resolve(),a.qids)
    else:
        try:run(a.root.resolve())
        except Exception as exc:
            (a.root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(exc)))+'\n');raise
if __name__=='__main__':main()
