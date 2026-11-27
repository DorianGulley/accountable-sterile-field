#!/usr/bin/env python3
"""Resumable extraction-only idea-5 cloud worker using the immutable baseline package."""
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
import urllib.request


def select_windows(windows, counts, seed):
    rng = random.Random(seed)
    selected = []
    for duration in (3, 8, 32):
        pool = sorted(q for q,w in windows.items() if w['W'] == duration)
        n = counts[str(duration)]
        if n is None:
            selected.extend(pool); continue
        if not 0 <= n <= len(pool):
            raise ValueError(f'Invalid {duration}s count {n}; available {len(pool)}')
        positive = [q for q in pool if any(v != 'E' for v in windows[q]['gold'].values())]
        positive_set = set(positive)
        negative = [q for q in pool if q not in positive_set]
        rng.shuffle(positive); rng.shuffle(negative)
        ordered = []
        for i in range(max(len(positive), len(negative))):
            if i < len(positive): ordered.append(positive[i])
            if i < len(negative): ordered.append(negative[i])
        selected.extend(ordered[:n])
    if not selected: raise ValueError('Empty selection')
    return selected


def count_prompt_tokens(tokenizer, messages, image_count):
    tokens=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
    if hasattr(tokens,'keys'): tokens=tokens['input_ids']
    if tokens and isinstance(tokens[0],list): tokens=tokens[0]
    image_id=tokenizer.convert_tokens_to_ids('<|image_pad|>')
    if tokens.count(image_id)!=image_count:
        raise ValueError('Tokenizer template did not preserve the image placeholders')
    return len(tokens)+143*image_count


def main(root):
    c = json.loads((root/'config.json').read_text())
    sys.path.insert(0, str(root/'arm_scripts'))
    import arms_lib as L
    if c.get('fact_quality'):
        os.environ['EVIDENCE_FACT_QUALITY'] = '1'
    import evidence_c4 as E
    E.MAX_MODEL_LEN = c['server_settings']['max_model_len']
    def state(stage, **extra):
        E.durable_write(root/'status.json', (json.dumps(dict(stage=stage, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra))+'\n').encode())
    def checked(args):
        print('$', ' '.join(map(str,args)), flush=True)
        subprocess.run(list(map(str,args)), check=True, env=dict(os.environ, MODEL_ID=c['model'], EVIDENCE_SERVER_SETTINGS=json.dumps(c['server_settings']), EVIDENCE_FACT_QUALITY='1' if c.get('fact_quality') else '0'))
    try:
        source = Path(c['source_run_dir']); arms=root/'arms'; arms.mkdir(exist_ok=True)
        state('selection')
        with (source/'kit/data/inputs_full_min0.4.pkl').open('rb') as f: windows=pickle.load(f)
        dev, test=L.split_sessions([dict(qid=q,session=w['session']) for q,w in sorted(windows.items())], c['dev_sessions'], c['seed'])
        split={q: ('dev' if q in set(dev) else 'test') for q in windows}
        pool={q:w for q,w in windows.items() if c['arm_split']=='all' or split[q]==c['arm_split']}
        qids=select_windows(pool,c['counts'],c['seed']); wanted=set(qids)
        selection=[dict(qid=q,W=windows[q]['W'],session=windows[q]['session'],split=split[q],
                        has_violation=any(v!='E' for v in windows[q]['gold'].values())) for q in qids]
        E.durable_write(root/'selection.json',(json.dumps(selection,indent=2)+'\n').encode())
        state('prepare',windows=len(qids))
        path=source/'pkg/requests_qwen_run.jsonl'
        units={}
        with path.open() as f:
            for line in f:
                r=json.loads(line)
                if r['qid'] in wanted and r['cond'] in {'C0','C4'}:
                    key=(r['qid'],r['cond'])
                    if key in units: raise ValueError('Duplicate baseline request')
                    units[key]=r
        if len(units)!=2*len(qids): raise ValueError('Missing baseline input units')
        manifests=[E.build_manifest(units[(q,'C4')],units[(q,'C0')]) for q in qids]
        E.durable_write(arms/'evidence_c4_manifests.jsonl', ''.join(json.dumps(m)+'\n' for m in manifests).encode())
        estimates={}
        for m in manifests:
            for part in m['parts']:
                est=E.estimate_tokens(E.extraction_messages(m,part,E.evidence_schema(m,part)))
                key=str(m['W']); row=estimates.setdefault(key,dict(parts=0,parts_likely_over_limit=0,largest_prompt_estimate=0))
                row['parts']+=1; row['parts_likely_over_limit']+=est+c['extract_max_tokens']>E.MAX_MODEL_LEN
                row['largest_prompt_estimate']=max(row['largest_prompt_estimate'],est)
                from urllib.parse import urlparse, unquote
                for frame in part['frames']:
                    path=Path(unquote(urlparse(frame['url']).path))
                    if not path.is_file(): raise ValueError(f'Missing source frame: {path}')
        report=dict(windows=len(qids),extraction_estimate=estimates,extract_max_tokens=c['extract_max_tokens'],
                    prompt_sha256=E.PROMPT_HASHES,schema_sha256=E.SCHEMA_HASH,max_model_len=E.MAX_MODEL_LEN)
        E.durable_write(arms/'evidence_c4_make.json',(json.dumps(report,indent=2)+'\n').encode())
        # Exact checkpoint tokenizer count replaces the character estimate as a
        # launch gate. Reserve room for the validator's correction message.
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(c['model'],local_files_only=True)
        maximum=0
        for m in manifests:
            for part in m['parts']:
                messages=E.extraction_messages(m,part,E.evidence_schema(m,part))
                count=count_prompt_tokens(tokenizer,messages,len(part['frames']))
                maximum=max(maximum,count)
                if count+c['extract_max_tokens']+512>E.MAX_MODEL_LEN:
                    raise ValueError(f'{m["qid"]}: tokenized prompt {count} plus output and retry reserve exceeds server capacity')
        report['max_tokenized_prompt']=maximum
        report['tokenizer_capacity_passed']=True
        E.durable_write(arms/'evidence_c4_make.json',(json.dumps(report,indent=2)+'\n').encode())
        state('waiting_for_server',windows=len(qids))
        for attempt in range(240):
            try:
                with urllib.request.urlopen('http://localhost:8000/v1/models',timeout=5) as r: models=json.load(r)
                if c['model'] in [x['id'] for x in models['data']]: break
            except (OSError,ValueError): pass
            if attempt > 3 and subprocess.run(['pgrep','-f','[v]llm serve'],stdout=subprocess.DEVNULL).returncode:
                raise RuntimeError('vLLM exited during startup; inspect vllm.log before retrying')
            time.sleep(5)
        else: raise RuntimeError('Server readiness timed out')
        checked([sys.executable,'-m','pip','freeze'])
        state('schema_smoke',windows=len(qids))
        checked([sys.executable,root/'arm_scripts/evidence_c4.py','smoke','--arms-dir',arms,'--extract-only'])
        state('inference_evidence_c4',windows=len(qids))
        checked([sys.executable,root/'arm_scripts/evidence_c4.py','run','--arms-dir',arms,'--out-dir',root,
                 '--workers',c['workers'],'--extract-max-tokens',c['extract_max_tokens'],'--extract-only','--retry-failed',*(['--cache-parts'] if c.get('cache_parts') else []),*(['--serial-long'] if c.get('serial_long') else [])])
        report=json.loads((root/'evidence_c4_extraction_status.json').read_text())
        state('complete' if report['complete'] else 'needs_review',extraction=report)
    except Exception as exc:
        state('failed',error=str(exc)); raise


if __name__=='__main__': main(Path(sys.argv[1]))
