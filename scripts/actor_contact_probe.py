#!/usr/bin/env python3
"""Actor-bound, single-frame physical contact sensing for C-supplement diagnostics."""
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

SYSTEM='''Report visible physical facts only; do not classify violations. Both images show the SAME instant and SAME tracked person.
The target person is identified by RED corner brackets and the supplied normalized box coordinates, not by reading tiny ID text.
Trust the supplied tracker identity when the person is visible; use U if occluded. Other people are not the target.
The first image gives workspace context. The second gives another view of the target at the same instant.
field identifies the workspace involved: back_table (a draped instrument worktable), mayo_stand, operative_patient_field,
anesthesia_or_other_equipment, or unclear. Blue clothing is not a workspace. Anesthesia-side equipment/drapes are not the operative patient field.
handling means the TARGET visibly grips, manipulates, sorts or places instruments/components belonging to that workspace.
Handling instruments counts as object contact even without touching the tabletop. A scanner or personal device merely held over the field does not count as handling field instruments.
surface_touch means direct TARGET body/hand contact with the workspace surface/drape itself. Hovering alone is not contact.
T=clearly visible, F=clearly contradicted by visible evidence, U=uncertain/occluded. Do not infer contact from box overlap.
Do not infer physical facts from someone's zone, attire or whether an action is permitted. State only what the images show.
Return the specified JSON; keep the note to one short sentence of at most 16 words.'''
FIELDS=['back_table','mayo_stand','operative_patient_field','anesthesia_or_other_equipment','unclear']
SCHEMA=dict(type='object',additionalProperties=False,required=['field','handling','surface_touch','note'],properties=dict(
 field={'enum':FIELDS},handling={'enum':['T','F','U']},surface_touch={'enum':['T','F','U']},note={'type':'string','maxLength':140}))
VERIFICATION_SYSTEM=SYSTEM+'''
Additionally report target_clothing: long_sleeved_gown means a covering surgical-style gown, scrub_uniform means a visibly ordinary scrub top, unclear means occluded/uncertain. Do not infer garment from zone or blue color.
Report object_type for what the TARGET handles: field_instrument means an instrument/component visibly belonging to the identified sterile workspace; personal_device includes scanner, phone, handheld reader; other_equipment is other equipment; none means visibly empty hands; unclear preserves uncertainty.
Do not assign an occluded person's neighbor's hands to the target. Holding an unidentified object near a stand does not establish that it belongs to the sterile field. Gloves alone do not establish a gown.'''
VERIFICATION_SCHEMA=json.loads(json.dumps(SCHEMA))
VERIFICATION_SCHEMA['required']+=['target_clothing','object_type']
VERIFICATION_SCHEMA['properties'].update(target_clothing={'enum':['long_sleeved_gown','scrub_uniform','unclear']},object_type={'enum':['field_instrument','personal_device','other_equipment','none','unclear']})


def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def contact_spans(rows,manifest,verification=False,merge_fields=False):
    """C-only support, independent of gold and baseline: repeated contact + outside context."""
    import graph_evidence_contract as G
    entries=list(G.zone_entries(dict(ids=manifest['ids'],W=manifest['W'],context={'zone_'+p:v for p,v in manifest['context'].items()})))
    lookup={(r['person'],r['n']):r for r in rows};out={}
    for person in manifest['ids']:
        groups=[];group=[];field=None
        for f in manifest['frames']:
            r=lookup.get((person,f['n']));o=r['observation'] if r else {}
            zone_values={e['sterile'] for e in entries if e['person']==person and e['start_s']<=f['t']<e['end_s']}
            known_outside=zone_values=={False}
            verified=(not verification or (o.get('target_clothing')=='scrub_uniform' and
                      (o.get('surface_touch')=='T' or (o.get('handling')=='T' and o.get('object_type')=='field_instrument'))))
            positive=(known_outside and o.get('field') in {'back_table','mayo_stand','operative_patient_field'}
                      and 'T' in (o.get('handling'),o.get('surface_touch')) and verified)
            if positive and (not group or o['field']==field or merge_fields):
                group.append(r);field=o['field']
            else:
                if len(group)>=2:groups.append(group)
                group=[r] if positive else [];field=o.get('field') if positive else None
        if len(group)>=2:groups.append(group)
        if groups:
            best=max(groups,key=lambda g:(len(g),g[-1]['t']-g[0]['t'],-g[0]['t']))
            out[person]=dict(**{'class':'C'},start_s=best[0]['t'],end_s=min(manifest['W'],best[-1]['t']+.2),
                             field=best[0]['observation']['field'],support_ids=[r['id'] for r in best],context_id='zone_'+person)
            if merge_fields:out[person]['observed_field_types']=sorted({r['observation']['field'] for r in best})
    return out


def analyze(root,merge_fields=False):
    sys.path.insert(0,str(root))
    import analyze_baseline as A
    import trial_visual_api as F
    manifest=json.load(open(root/'focused_manifest.json'));data=json.load(open(root/'actor_inputs.json'))
    path=root/'results/actor_contact_evidence.jsonl'
    rows=F.rows(path);items={(x['qid'],x['person'],x['n']):x for x in data['frames']}
    c=json.load(open(root/'config.json'));arms=c.get('arms',['overview','context','torso']);source=hashlib.sha256((root/'worker.py').read_bytes()).hexdigest()
    verification=c.get('sensor_mode')=='contact_verification'
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate observations')
    for r in rows:
        binding=dict(source=source,item=items[(r['qid'],r['person'],r['n'])],arm=r['arm'],model=c['model'],server=c['server_settings'])
        if c.get('sensor_mode'):binding['sensor_mode']=c['sensor_mode']
        expected=sha(binding)
        if r['signature']!=expected or r['observation_sha256']!=sha(r['observation']):raise ValueError('Observation provenance mismatch')
        validate(r['observation'],verification)
    with (root/'kit/data/inputs_full_min0.4.pkl').open('rb') as f:allwindows=pickle.load(f)
    windows={m['qid']:allwindows[m['qid']] for m in manifest};intervals=json.load(open(root/'kit/data/gold_intervals_full.json'))
    baseline_path=root/'baseline_c4.jsonl'
    if not baseline_path.exists():baseline_path=root.parent/'full-v2-001/results/out_qwen_bf16.jsonl'
    baseline=F.rows(baseline_path);baseline=[r for r in baseline if r['qid'] in windows and r['cond']=='C4'];base={r['qid']:r for r in baseline}
    bp,bu,_=A.evaluate(baseline,windows,intervals,['C4']);status=json.load(open(root/'results/status.json'))
    report=dict(status=status,validated=len(rows),expected=len(arms)*len(data['frames']),baseline=A.summary(bp,bu),policy='C supplement of baseline E only; repeated field contact, unsterile membership, identified field; hovering is insufficient',arms={})
    if verification:report['policy']+='; conservative guard requires visible ordinary scrub uniform and field-owned instrument handling or direct surface touch'
    if merge_fields:report['policy']+='; adjacent positive designated-field samples may change field subtype; negatives, unknowns and missing samples still break support'
    report['baseline_cohorts']={cohort:A.summary([x for x in bp if next(m for m in manifest if m['qid']==x['qid']).get('eval_cohort','diagnostic')==cohort],[x for x in bu if next(m for m in manifest if m['qid']==x['qid']).get('eval_cohort','diagnostic')==cohort]) for cohort in {m.get('eval_cohort','diagnostic') for m in manifest}}
    out=root/('analysis_merged_fields' if merge_fields else 'analysis');out.mkdir(exist_ok=True)
    for arm in c.get('arms',['overview','context','torso']):
        predictions=[];support=[]
        for m in manifest:
            spans=contact_spans([r for r in rows if r['qid']==m['qid'] and r['arm']==arm],m,verification,merge_fields)
            original=base[m['qid']];obj=json.loads(original['text'])
            for person,event in spans.items():
                if obj.get(person,{}).get('class')=='E':
                    obj[person]={k:event[k] for k in ['class','start_s','end_s']};support.append(dict(qid=m['qid'],person=person,**event))
            predictions.append(dict(original,text=json.dumps(obj)))
        p,u,_=A.evaluate(predictions,windows,intervals,['C4'])
        report['arms'][arm]=dict(metrics=A.summary(p,u),c_metrics=A.class_metrics(p,'C'),corrections=[dict(qid=r['qid'],person=r['person'],gold=r['gold'],prediction=r['prediction'],tiou=r['tiou']) for r in p if any(s['qid']==r['qid'] and s['person']==r['person'] for s in support)],support=support,cohort_metrics={cohort:A.summary([x for x in p if next(m for m in manifest if m['qid']==x['qid']).get('eval_cohort','diagnostic')==cohort],[x for x in u if next(m for m in manifest if m['qid']==x['qid']).get('eval_cohort','diagnostic')==cohort]) for cohort in {m.get('eval_cohort','diagnostic') for m in manifest}})
        (out/(arm+'_predictions.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in predictions))
    report['assessment_is_final']=status.get('stage')=='complete' and len(rows)==report['expected']
    report['analysis_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'paired_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


def prepare(root,qids):
    from PIL import Image,ImageDraw,ImageFont
    with (root/'kit/data/inputs_full_min0.4.pkl').open('rb') as f:windows=pickle.load(f)
    originals={m['qid']:m for m in json.load(open(root/'focused_manifest.json'))}
    config=json.load(open(root/'config.json')) if (root/'config.json').exists() else {}
    raw=Path(config.get('preparation_raw_dir',root.parent/'temporal-focused-dev-001/raw'));assets=root/'actor_assets';assets.mkdir(exist_ok=True)
    eligible_only=config.get('preparation_eligible_only',False)
    if eligible_only:
        import graph_evidence_contract as G
        baseline={r['qid']:json.loads(r['text']) for r in map(json.loads,(root/'baseline_c4.jsonl').read_text().splitlines())}
        zones={q:list(G.zone_entries(dict(ids=m['ids'],W=m['W'],context={'zone_'+p:v for p,v in m['context'].items()}))) for q,m in originals.items()}
    font=ImageFont.truetype(str(root/'kit/fonts/DejaVuSans-Bold.ttf'),13);jobs=[]
    def render(im,b,rect,name,p):
        size=(384,384) if rect[2]-rect[0]==rect[3]-rect[1] else (512,288)
        out=im.crop(rect).resize(size,Image.Resampling.LANCZOS);d=ImageDraw.Draw(out)
        x1,y1,x2,y2=[(v-off)*scale for v,off,scale in [(b.x1,rect[0],size[0]/(rect[2]-rect[0])),(b.y1,rect[1],size[1]/(rect[3]-rect[1])),(b.x2,rect[0],size[0]/(rect[2]-rect[0])),(b.y2,rect[1],size[1]/(rect[3]-rect[1]))]]
        x1,y1,x2,y2=[max(1,min(v,m-2)) for v,m in zip((x1,y1,x2,y2),(size[0],size[1],size[0],size[1]))]
        for x,y,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            d.line((x+dx*10,y,x,y,x,y+dy*10),fill='red',width=3)
        d.text((max(0,x1),max(0,y1-15)),p,fill='white',stroke_width=2,stroke_fill='red',font=font)
        out.save(assets/name,quality=92)
        return dict(file=name,box=[round(v*1000/m) for v,m in zip((x1,y1,x2,y2),(size[0],size[1],size[0],size[1]))],sha256=hashlib.sha256((assets/name).read_bytes()).hexdigest(),pixels=size[0]*size[1])
    for q in qids:
        m=originals[q];w=windows[q]
        for frame in m['frames']:
            bs=w['boxes'][w['boxes'].frame_index==w['s0']+frame['n']]
            people=[p for p in m['visible_ids'] if p in bs.P.values]
            if eligible_only:
                people=[p for p in people if baseline[q].get(p,{}).get('class')=='E' and {e['sterile'] for e in zones[q] if e['person']==p and e['start_s']<=frame['t']<e['end_s']}=={False}]
            if not people:continue
            im=Image.open(raw/f"{w['session']}_axis4_{w['s0']+frame['n']:06d}.jpg")
            for person in people:
                own=bs[bs.P==person]
                if own.empty:continue # Unobserved IDs remain unknown, without a GPU query.
                b=own.iloc[0];cx=(b.x1+b.x2)/2;cy=(b.y1+b.y2)/2
                left=max(0,min(3840-1536,round(cx-768)));top=max(0,min(2160-864,round(cy-432)))
                tightleft=max(0,min(3840-512,round(cx-256)));tighttop=max(0,min(2160-512,round(cy-256)))
                views={}
                for kind,rect in [('overview',(0,0,3840,2160)),('context',(left,top,left+1536,top+864)),('torso',(tightleft,tighttop,tightleft+512,tighttop+512))]:
                    if kind not in config.get('preparation_views',['overview','context','torso']):continue
                    views[kind]=render(im,b,rect,f'{q}_{person}_{frame["n"]:03d}_{kind}.jpg',person)
                jobs.append(dict(qid=q,person=person,t=frame['t'],n=frame['n'],views=views))
    (root/'actor_inputs.json').write_text(json.dumps(dict(method='actor-bound-contact-v1',frames=jobs),indent=2)+'\n')
    print('Prepared',len(jobs),'visible person-frames;',3*len(jobs),'paired-view queries')


def validate(obj,verification=False):
    jsonschema.validate(obj,VERIFICATION_SCHEMA if verification else SCHEMA)
    if obj['field']=='unclear' and (obj['handling']!='U' or obj['surface_touch']!='U'):
        raise ValueError('Unclear workspace requires uncertain contact states')


def run(root):
    sys.path[:0]=[str(root),str(root/'arm_scripts')]
    import trial_visual_api as F
    from evidence_c4 import durable_write
    c=json.load(open(root/'config.json'));data=json.load(open(root/'actor_inputs.json'));out=root/'actor_contact_evidence.jsonl';attempts=root/'actor_contact_attempts.jsonl'
    verification=c.get('sensor_mode')=='contact_verification'
    schema=VERIFICATION_SCHEMA if verification else SCHEMA
    system=VERIFICATION_SYSTEM if verification else SYSTEM
    def state(stage,**kw):durable_write(root/'status.json',(json.dumps(dict(stage=stage,**kw))+'\n').encode())
    state('waiting_for_server')
    for i in range(240):
        try:
            with urllib.request.urlopen('http://localhost:8000/v1/models',timeout=4) as f:models=json.load(f)
            if c['model'] in [m['id'] for m in models['data']]:break
        except OSError:pass
        if i>3 and subprocess.run(['pgrep','-f','[v]llm serve'],stdout=subprocess.DEVNULL).returncode:raise RuntimeError('vLLM exited during startup')
        time.sleep(5)
    else:raise RuntimeError('Readiness timed out')
    savedrows=F.rows(out,repair=True);saved={r['id']:r for r in savedrows};F.rows(attempts,repair=True)
    if len(saved)!=len(savedrows):raise ValueError('Duplicate cached query IDs')
    arms=c.get('arms',['overview','context','torso'])
    jobs=[(item,arm) for item in data['frames'] for arm in arms]
    state('inference_actor_contact',expected=len(jobs),cached=len(saved))
    def work(job):
        item,arm=job;key=f'{item["qid"]}|{item["person"]}|{item["n"]}|{arm}';views=[item['views']['context'],item['views'][arm]]
        content=[]
        for i,v in enumerate(views):
            path=root/'actor_assets'/v['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=v['sha256']:raise ValueError('Image checksum mismatch')
            content += [dict(type='text',text=f'View {i}; same target at t={item["t"]} s; red target box (0-1000): {v["box"]}'),dict(type='image_url',image_url=dict(url=path.as_uri()))]
        content.append(dict(type='text',text='Assess only the tracked target in the red brackets. Return JSON with this schema:\n'+json.dumps(schema)))
        messages=[dict(role='system',content=system),dict(role='user',content=content)]
        binding=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),item=item,arm=arm,model=c['model'],server=c['server_settings'])
        if c.get('sensor_mode'):binding['sensor_mode']=c['sensor_mode']
        signature=sha(binding)
        if key in saved:
            row=saved[key]
            if row['signature']!=signature or row['observation_sha256']!=sha(row['observation']):raise ValueError('Cached provenance mismatch')
            validate(row['observation'],verification);return dict(row,_cached=True),[]
        logs=[]
        for n in range(2):
            body=dict(model=c['model'],messages=messages,temperature=0,seed=2026,max_tokens=256 if verification else 192,structured_outputs={'json':F.decoding_schema(schema)})
            t=time.time()
            try:
                req=urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=180) as f:res=json.load(f)
                ch=res['choices'][0];raw=ch['message']['content'];entry=dict(id=key,attempt=n+1,raw=raw,finish=ch['finish_reason'],usage=res.get('usage'),seconds=time.time()-t);logs.append(entry)
                if ch['finish_reason']!='stop':raise ValueError('Truncated response')
                obj=json.loads(raw);validate(obj,verification)
                return dict(id=key,qid=item['qid'],person=item['person'],t=item['t'],n=item['n'],arm=arm,signature=signature,observation=obj,observation_sha256=sha(obj)),logs
            except Exception as exc:
                detail=str(exc)
                if isinstance(exc,urllib.error.HTTPError):detail+=': '+exc.read().decode(errors='replace')[:1600]
                if not logs or logs[-1]['attempt']!=n+1:logs.append(dict(id=key,attempt=n+1))
                logs[-1]['error']=detail[:2000]
                if isinstance(exc,urllib.error.HTTPError) and exc.code==400:return None,logs
                messages=messages[:2]+[dict(role='user',content='Validation issue: '+detail[:400]+'. Preserve uncertainty when correcting the format.')]
        return None,logs
    failed=[]
    # One actual request gates the batch; cached results are independently bound.
    if jobs:
        first=jobs.pop(0);row,logs=work(first)
        for l in logs:F.append(attempts,l)
        if row:
            if not row.get('_cached'):F.append(out,row)
        elif any('HTTP Error 400' in l.get('error','') for l in logs):raise RuntimeError(logs[-1]['error'])
        else:failed.append(logs[-1]['id'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=c.get('workers',8)) as pool:
        pending=[pool.submit(work,j) for j in jobs]
        for i,future in enumerate(concurrent.futures.as_completed(pending),1):
            row,logs=future.result()
            for l in logs:F.append(attempts,l)
            if row:
                if not row.get('_cached'):F.append(out,row)
            else:
                failed.append(logs[-1]['id'])
                if any('HTTP Error 400' in l.get('error','') for l in logs):
                    for f in pending:f.cancel()
                    raise RuntimeError(logs[-1]['error'])
            print('Actor-contact completed',i,'/',len(jobs),'failed',len(failed),flush=True)
    state('complete' if not failed else 'needs_review',failed=failed,completed=len(F.rows(out)),expected=len(arms)*len(data['frames']))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run','analyze']);p.add_argument('root',type=Path);p.add_argument('--qids',nargs='+',default=['q0006']);p.add_argument('--merge-designated-fields',action='store_true');a=p.parse_args()
    if a.mode=='prepare':prepare(a.root.resolve(),a.qids)
    elif a.mode=='analyze':
        sys.path.insert(0,str(a.root.resolve()));analyze(a.root.resolve(),a.merge_designated_fields)
    else:
        try:run(a.root.resolve())
        except Exception as exc:(a.root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(exc)))+'\n');raise
if __name__=='__main__':main()
