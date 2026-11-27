#!/usr/bin/env python3
"""Paired, closed-query visual-fact diagnostic. Gold is read only by offline analysis."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time
import urllib.request
import urllib.error
import jsonschema

VERSION = 'focused-paired-v1'
SYSTEM = '''Observe physical relations in an operating-room clip, without assigning violation classes.
The first image is a full-room overview anchor. Subsequent images are timestamped views of the same scene.
Yellow boxes identify people. Box overlap is not body contact. Labels can jump briefly: keep identity conservative.
T means clearly supported, F means clearly contradicted, U means not ascertainable (including occlusion or missing identity).
A static person next to another person is not passing. Passing requires relative movement past that other person.
Front-to-back is directional: the SUBJECT'S chest faces the OTHER person's back, not the reverse.
One foot is a physical 30.48 cm distance, not a pixel threshold. Use U when perspective/occlusion prevents a defensible estimate.
A hand visibly touching a surface has zero distance. Blue drapes and exposed sterile instruments help identify sterile surfaces;
being in a zone or wearing a gown alone does not prove contact, orientation, entry or proximity.
Context supplies zone membership only; a zone transition is not visual proof of entry. No invented observations.
For the strongest single relation requested, report one observation interval with two supporting frame indices if possible.
If no reliable relation exists, report U values and the full sampled interval. Never turn missing evidence into F.
Frame indices refer only to the timestamped views, not the overview anchor. Return the prescribed JSON only.'''
ZONE = '''Inspect ONLY {person}'s strongest clearly observed interaction with a sterile surface or region.
Check surfaces behind the person's back as well as the one they face. Prefer a visible entry/contact or back-to-surface proximity interaction; otherwise assess the closest surface without inventing a positive relation.
Choose its context zone name only if the correspondence is clear, otherwise use "unmapped sterile surface".
All predicates must refer to that SAME physical target and the SAME reported interval.
sterile: this target is sterile; within_one_foot: any body part is within one foot of it;
back_faces_zone: subject's BACK faces that target; contact: body physically touches it;
enters_zone: subject visibly moves from outside into it (not merely standing/working there).
Do not report another person's hands as this person's contact. Note visible support or the main ambiguity.'''
PAIR = '''Inspect ONLY {person} passing another person. Candidate other IDs, chosen by bounding-box gap, are {candidates}.
Choose the strongest observed candidate (or unknown). within_one_foot: physical proximity to that person;
passing: subject actually moves past them, not standing adjacent; front_faces_other_back: subject's chest faces THEIR back.
All predicates must concern the same pair and interval. Use U if candidate/subject is cropped out or identity is unclear.
Note visible motion or the main ambiguity.'''


def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def schema(m,p,task):
    import graph_evidence_contract as G
    zones=list(G.catalog(dict(ids=m['ids'],W=m['W'],context={'zone_'+k:v for k,v in m['context'].items()})))
    targets=zones+['unmapped sterile surface'] if task=='zone' else m['pairs'][p]+['unknown']
    predicates=['sterile','within_one_foot','back_faces_zone','contact','enters_zone'] if task=='zone' else ['within_one_foot','passing','front_faces_other_back']
    props=dict(target={'enum':targets},**{k:{'enum':['T','F','U']} for k in predicates},
        start_s={'enum':[f['t'] for f in m['frames']]},end_s={'enum':[f['t'] for f in m['frames']]},
        frame_indices={'type':'array','minItems':1,'maxItems':2,'uniqueItems':True,'items':{'type':'integer','minimum':0,'maximum':len(m['frames'])-1}},
        note={'type':'string','maxLength':240})
    return dict(type='object',additionalProperties=False,required=list(props),properties=props)


def decoding_schema(sch):
    # The decoder cannot enforce uniqueItems. Preserve it in validation and
    # use the same backend adapter as the established extraction pipeline.
    from evidence_c4 import inline
    return inline(sch)


def messages(root,m,p,task,arm):
    content=[dict(type='text',text='Full-room overview anchor, t=0 s'),dict(type='image_url',image_url=dict(url=(root/'assets'/m['frames'][0]['overview']).as_uri()))]
    for i,f in enumerate(m['frames']):
        name=f['overview'] if arm=='overview' else f['crops'][p]['file']
        content += [dict(type='text',text=f'Frame {i}, t={f["t"]} s; subject box present: {f["crops"][p]["box_present"]}'),
                    dict(type='image_url',image_url=dict(url=(root/'assets'/name).as_uri()))]
    instruction=(ZONE if task=='zone' else PAIR).format(person=p,candidates=m['pairs'][p])
    content.append(dict(type='text',text=instruction+'\nUse only the displayed timestamps as start_s/end_s; cite frames within that interval.\nLiteral zone context:\n'+'\n'.join(m['context'].values())))
    return [dict(role='system',content=SYSTEM),dict(role='user',content=content)]


def validate(obj,m,task,sch):
    jsonschema.validate(obj,sch)
    a,b=obj['start_s'],obj['end_s']
    if not (0<=a<=b<=m['frames'][-1]['t']): raise ValueError('Observation interval outside sampled times')
    if any(not a-1e-6<=m['frames'][i]['t']<=b+1e-6 for i in obj['frame_indices']):raise ValueError('Cited frame outside observation interval')
    if task=='pair' and obj['target']=='unknown' and any(obj[k]!='U' for k in ['within_one_foot','passing','front_faces_other_back']):raise ValueError('Unknown pair target must have unknown predicates')


def append(path,row):
    with path.open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())


def rows(path,repair=False):
    if not path.exists():return []
    data=path.read_bytes();lines=data.splitlines();out=[]
    for i,line in enumerate(lines):
        try:out.append(json.loads(line))
        except ValueError:
            if not repair or i!=len(lines)-1 or data.endswith(b'\n'):raise
            # Interrupted last append is removed before any subsequent writes.
            path.write_bytes(b'\n'.join(lines[:-1])+ (b'\n' if len(lines)>1 else b''))
    if repair and path.stat().st_size and not path.read_bytes().endswith(b'\n'):
        with path.open('ab') as f:f.write(b'\n');f.flush();os.fsync(f.fileno())
    return out


def run(root):
    config=json.loads((root/'config.json').read_text());manifest=json.loads((root/'focused_manifest.json').read_text())
    evidence=root/'focused_evidence.jsonl';attempts=root/'focused_attempts.jsonl'
    assets={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'assets').glob('*.jpg'))}
    signature=sha(dict(manifest=manifest,assets=assets,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model=config['model'],server=config['server_settings']))
    rows(attempts,repair=True)
    saved=rows(evidence,repair=True);cached={r['id']:r for r in saved}
    if len(cached)!=len(saved):raise ValueError('Duplicate cached query IDs')
    if any(r.get('observation_sha256')!=sha(r['observation']) for r in saved):raise ValueError('Cached observation checksum mismatch')
    if any(r['signature']!=signature for r in cached.values()):raise ValueError('Cached experiment provenance mismatch')
    def state(stage,**extra):(root/'status.json').write_text(json.dumps(dict(stage=stage,signature=signature,**extra))+'\n')
    state('waiting_for_server')
    for i in range(240):
        try:
            with urllib.request.urlopen('http://localhost:8000/v1/models',timeout=5) as f:models=json.load(f)
            if config['model'] in [m['id'] for m in models['data']]:break
        except OSError:pass
        if i>3 and subprocess.run(['pgrep','-f','[v]llm serve'],stdout=subprocess.DEVNULL).returncode:
            raise RuntimeError('vLLM exited during startup; inspect vllm.log')
        time.sleep(5)
    else:raise RuntimeError('Server readiness timed out')
    jobs=[]
    # Interleave arms and tasks to avoid confounding with server duration.
    for m in manifest:
        for p in m['visible_ids']:
            for task in ['zone','pair']:
                for arm in ['overview','focused']:
                    key='|'.join([m['qid'],p,task,arm])
                    if key not in cached:jobs.append((key,m,p,task,arm))
    state('inference',cached=len(cached),remaining=len(jobs));print('Pending queries',len(jobs),flush=True)
    def work(job):
        key,m,p,task,arm=job;sch=schema(m,p,task);msgs=messages(root,m,p,task,arm);logs=[]
        for n in range(2):
            body=dict(model=config['model'],messages=msgs,temperature=0,seed=2026,max_tokens=640,structured_outputs={'json':decoding_schema(sch)})
            start=time.time()
            try:
                req=urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=600) as f:res=json.load(f)
                choice=res['choices'][0];raw=choice['message']['content'];entry=dict(id=key,attempt=n+1,raw=raw,finish=choice['finish_reason'],usage=res.get('usage'),seconds=time.time()-start)
                logs.append(entry)
                if choice['finish_reason']!='stop':raise ValueError('Truncated response')
                obj=json.loads(raw);validate(obj,m,task,sch)
                return dict(id=key,qid=m['qid'],person=p,task=task,arm=arm,signature=signature,observation=obj,observation_sha256=sha(obj)),logs
            except Exception as exc:
                if not logs or logs[-1].get('attempt')!=n+1:logs.append(dict(id=key,attempt=n+1))
                detail=str(exc)
                if isinstance(exc,urllib.error.HTTPError):
                    detail += ': '+exc.read().decode(errors='replace')[:2000]
                    logs[-1]['http_status']=exc.code
                logs[-1]['error']=detail[:2400]
                if logs[-1].get('http_status')==400:return None,logs
                msgs=messages(root,m,p,task,arm)+[dict(role='user',content='Previous response failed validation: '+str(exc)[:400]+'. Correct it without changing unsupported claims to certainty.')]
        return None,logs
    # Validate actual backend acceptance for both schema families before fan-out.
    smoke=[]
    for task in ['zone','pair']:
        first=next((job for job in jobs if job[3]==task),None)
        if first is None:continue
        result,logs=work(first)
        for entry in logs:append(attempts,entry)
        if any(e.get('http_status')==400 for e in logs):
            raise RuntimeError('Backend rejected '+task+' schema: '+logs[-1]['error'])
        if result:
            append(evidence,result);smoke.append(first[0]);cached[first[0]]=result
    jobs=[job for job in jobs if job[0] not in smoke]
    failed=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        pending=[ex.submit(work,job) for job in jobs]
        for i,future in enumerate(concurrent.futures.as_completed(pending),1):
            result,logs=future.result()
            for entry in logs:append(attempts,entry)
            if result:append(evidence,result)
            else:
                failed.append(logs[-1]['id'])
                if any(e.get('http_status')==400 for e in logs):
                    for future in pending:future.cancel()
                    raise RuntimeError('Backend rejected request: '+logs[-1]['error'])
            print('Finished',i,'/',len(jobs),'failed',len(failed),flush=True)
    state('needs_review' if failed else 'complete',failed=failed,completed=len(cached)+len(jobs)-len(failed),expected=len(cached)+len(jobs))


def analyze(root):
    import pickle
    import temporal_rules as T
    import graph_evidence_contract as G
    import analyze_baseline as A
    manifest=json.loads((root/'focused_manifest.json').read_text());observations=rows(root/'results/focused_evidence.jsonl')
    if not observations:observations=rows(root/'focused_evidence.jsonl')
    config=json.loads((root/'config.json').read_text())
    assets={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'assets').glob('*.jpg'))}
    expected=sha(dict(manifest=manifest,assets=assets,source=hashlib.sha256((root/'worker.py').read_bytes()).hexdigest(),model=config['model'],server=config['server_settings']))
    if len({r['id'] for r in observations})!=len(observations):raise ValueError('Duplicate observed query IDs')
    lookup={m['qid']:m for m in manifest}
    for r in observations:
        if r['signature']!=expected or r['observation_sha256']!=sha(r['observation']):raise ValueError('Observation provenance/checksum mismatch')
        m=lookup[r['qid']];validate(r['observation'],m,r['task'],schema(m,r['person'],r['task']))
    kit=root/'kit/data'
    with (kit/'inputs_full_min0.4.pkl').open('rb') as source:windows=pickle.load(source)
    intervals=json.loads((kit/'gold_intervals_full.json').read_text())
    scope={m['qid']:windows[m['qid']] for m in manifest}
    baseline_path=root.parent/'full-v2-001/results/out_qwen_bf16.jsonl'
    baseline=[r for r in rows(baseline_path) if r['qid'] in scope and r['cond']=='C4']
    baseline_index={r['qid']:r for r in baseline}
    bp,bu,_=A.evaluate(baseline,scope,intervals,['C4'])
    clean={q for q,w in scope.items() if not w.get('flags')}
    def clean_metrics(people,units):return A.summary([p for p in people if p['qid'] in clean],[u for u in units if u['qid'] in clean])
    status_path=root/'results/status.json'
    if not status_path.exists():status_path=root/'status.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else {'stage':'unavailable'}
    expected_queries=4*sum(len(m['visible_ids']) for m in manifest)
    report={'extraction_status':status,'validated_queries':len(observations),'expected_queries':expected_queries,
            'assessment_is_final':status.get('stage')=='complete' and len(observations)==expected_queries,
            'baseline':dict(metrics=A.summary(bp,bu),clean_window_metrics=clean_metrics(bp,bu)),
            'flagged_windows':{q:w['flags'] for q,w in scope.items() if w.get('flags')}};graphs=[]
    for arm in ['overview','focused']:
        predictions=[];grounding_rejections=[]
        for item in manifest:
            q=item['qid'];part=dict(part_id='part1',a=0,b=item['W'],frames=[dict(frame_id=f'f{i}',t=f['t']) for i,f in enumerate(item['frames'])])
            m=dict(qid=q,W=item['W'],ids=item['ids'],parts=[part],context={'zone_'+p:s for p,s in item['context'].items()})
            facts=[]
            for r in observations:
                if (r['qid'],r['arm'])!=(q,arm):continue
                o=r['observation'];task=r['task'];target=o['target']
                if target=='unknown':continue
                physical=['within_one_foot','back_faces_zone','contact','enters_zone'] if task=='zone' else ['within_one_foot','passing','front_faces_other_back']
                required=[r['person']]+([target] if task=='pair' else [])
                absent=[dict(frame_index=i,person=p) for i in o['frame_indices'] for p in required
                        if not item['frames'][i]['crops'][p]['box_present']]
                if absent and any(o[k]!='U' for k in physical):
                    grounding_rejections.append(dict(id=r['id'],reason='Behavior cited without an annotated subject/pair identity',absent=absent))
                    continue
                for pred,val in o.items():
                    if pred not in ['sterile','within_one_foot','back_faces_zone','contact','enters_zone','passing','front_faces_other_back']:continue
                    facts.append(dict(fact_id=f'v{len(facts)}',person=r['person'],target_type='zone' if task=='zone' else 'person',target=target,predicate='target_zone_is_sterile' if pred=='sterile' else pred,value=val,start_s=o['start_s'],end_s=o['end_s'],frame_ids=[f'f{i}' for i in o['frame_indices']],source='visual',context_ids=[],note=o['note']))
            # Canonical zone types retain their literal context edges. Contradictory
            # visual/context sterility becomes U in the graph; unmapped surfaces
            # retain only their explicit visual sterility observation.
            facts+=G.context_facts(m,part,facts)
            record=dict(parts=[dict(part,coverage={},facts=facts)])
            graph=T.decide(m,record);graph['arm']=arm;graphs.append(graph)
            pred={p:d['prediction'] for p,d in graph['decisions'].items() if d['status']=='supported'}
            predictions.append(dict(qid=q,custom_id=q+'|C4',cond='C4',W=item['W'],text=json.dumps(pred)))
        dest=root/'analysis'/arm;dest.mkdir(parents=True,exist_ok=True);out=dest/'predictions.jsonl';out.write_text(''.join(json.dumps(p)+'\n' for p in predictions))
        people,units,_=A.evaluate(predictions,{m['qid']:windows[m['qid']] for m in manifest},intervals,['C4'])
        (dest/'people.json').write_text(json.dumps(people,indent=2));(dest/'units.json').write_text(json.dumps(units,indent=2))
        hybrid=[]
        for row in predictions:
            base=json.loads(baseline_index[row['qid']]['text']);base.update(json.loads(row['text']))
            hybrid.append(dict(row,text=json.dumps(base)))
        hp,hu,_=A.evaluate(hybrid,scope,intervals,['C4'])
        (dest/'baseline_fallback_predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in hybrid))
        report[arm]=dict(metrics=A.summary(people,units),clean_window_metrics=clean_metrics(people,units),baseline_fallback_metrics=A.summary(hp,hu),baseline_fallback_clean_window_metrics=clean_metrics(hp,hu),grounding_rejections=grounding_rejections,split_metrics={split:A.summary([p for p in people if p['qid'] in {m['qid'] for m in manifest if m['split']==split}],[u for u in units if u['qid'] in {m['qid'] for m in manifest if m['split']==split}]) for split in ['diagnostic','confirmation']},people=len(people),supported=sum(p['prediction']!='INVALID' for p in people),correct_violations=sum(p['prediction']==p['gold'] and p['gold']!='E' for p in people),gold_violations=sum(p['gold']!='E' for p in people),predictions=[dict(qid=p['qid'],person=p['person'],gold=p['gold'],prediction=p['prediction']) for p in people if p['prediction']!='INVALID'])
    (root/'analysis/graphs.json').write_text(json.dumps(graphs,indent=2));(root/'analysis/paired_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=['run','analyze']);ap.add_argument('root',type=Path);a=ap.parse_args();root=a.root.resolve();sys.path.insert(0,str(root/'arm_scripts'))
    if a.mode=='analyze':analyze(root)
    else:
        try:run(root)
        except Exception as e:
            (root/'status.json').write_text(json.dumps(dict(stage='failed',error=str(e)))+'\n');raise
if __name__=='__main__':main()
