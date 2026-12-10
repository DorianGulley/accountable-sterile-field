"""Durable subset client shared by grounded physical sensors; no labels read."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import urllib.error

def run(root, sensor):
    request_spec=sensor.request_spec; images=sensor.images; validate=sensor.validate; sha=sensor.sha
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
            pair=[dict(type='image_url',image_url=dict(url=path.as_uri())),dict(type='text',text=text)]
            content.extend(pair if spec.get('image_first') else list(reversed(pair)))
        content.append(dict(type='text',text=spec['prompt']+'\nReturn this JSON schema: '+json.dumps(spec['schema'])))
        messages=([dict(role='system',content=spec['system'])] if spec.get('system') else [])+[dict(role='user',content=content)];base_messages=list(messages);logs=[]
        for attempt in range(2):
            payload=dict(model=c['model'],messages=messages,temperature=0,seed=2026,max_tokens=spec['max_tokens'])
            if spec.get('guided',True):payload['structured_outputs']={'json':F.decoding_schema(spec['schema'])}
            start=time.time()
            try:
                req=urllib.request.Request('http://localhost:8000/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=240) as f:response=json.load(f)
                choice=response['choices'][0];raw=choice['message']['content'];logs.append(dict(id=job['id'],attempt=attempt+1,raw=raw,finish=choice['finish_reason'],usage=response.get('usage'),seconds=time.time()-start))
                if choice['finish_reason']!='stop':raise ValueError('Truncated response')
                observation=sensor.parse_raw(raw,job) if hasattr(sensor,'parse_raw') else json.loads(raw);validate(observation,job)
                return dict(id=job['id'],qid=job['qid'],n=job.get('n',-1),task=job['task'],signature=fingerprint,observation=observation,observation_sha256=sha(observation),worker_sha256=hashlib.sha256(Path(sensor.__file__).read_bytes()).hexdigest(),client_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),logs
            except Exception as exc:
                if not logs or logs[-1]['attempt']!=attempt+1:logs.append(dict(id=job['id'],attempt=attempt+1))
                detail=str(exc)
                if isinstance(exc,urllib.error.HTTPError):detail+=': '+exc.read().decode(errors='replace')[:1800]
                logs[-1]['error']=detail
                if isinstance(exc,urllib.error.HTTPError) and exc.code==400:return False,logs
                messages=base_messages+[dict(role='user',content='Validation issue: '+detail[:350]+'. Correct the format while preserving uncertainty.')]
        return False,logs
    failed=[];pending=list(jobs)
    for task in ['workspace','zone','pair']:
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

