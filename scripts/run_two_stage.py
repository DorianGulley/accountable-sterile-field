#!/usr/bin/env python3
"""Runs arms 1 and 1+4 on the local vLLM server: shared extraction, then text-only decisions.

  MODEL_ID=Qwen/Qwen3-VL-8B-Instruct python3 run_two_stage.py --arms-dir arms --out-dir . [--workers 2] [--limit N]

Stage 1 runs each window's extraction once (facts.jsonl); every 32 s part is extracted on its own, with
times from the start of the clip. Stage 2 runs one decision per window x condition x arm
(out_arm-1.jsonl, out_arm-1+4.jsonl), in the row format of the kit's run_units.py, so the existing
analysis scores them unchanged. Decoding as in the kit: greedy, seed 2026, one retry with a restated
format. Resumable: finished windows and decisions are skipped. Standard library only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms_lib as L

URL = os.environ.get('VLLM_URL', 'http://localhost:8000/v1/chat/completions')
# Same wording as the kit's run_units.py, so decision retries match the baseline.
RESTATE = ('Your answer did not follow the required format. Respond with JSON only, one key per labeled person ({ids}); each value is an object '
           '{{"class": "A"|"B"|"C"|"D"|"E", "start_s": number or null, "end_s": number or null}}; for A-D give start_s < end_s between 0 and {W}, for E give null.')


def valid_answer(text, ids, W):
    """The kit runner's validity rule for a final answer."""
    d = L.first_obj(text)
    if not isinstance(d, dict) or set(d) != set(ids):
        return None
    for v in d.values():
        if not isinstance(v, dict) or v.get('class') not in list('ABCDE'):
            return None
        a, b = v.get('start_s'), v.get('end_s')
        if not ((a is None and b is None) if v['class'] == 'E' else (L.is_number(a) and L.is_number(b) and 0 <= a < b <= W)):
            return None
    return d


def http_call(messages, max_tokens):
    body = json.dumps(dict(model=os.environ['MODEL_ID'], messages=messages, temperature=0.0,
                           max_tokens=max_tokens, seed=2026)).encode()
    err = None
    for _ in range(3):
        try:
            request = urllib.request.Request(URL, body, {'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(request, timeout=1800))
        except Exception as e:  # network or server error: retry, then report
            err = {'_error': str(e)[:300]}
            time.sleep(5)
    return err


CALL = http_call  # replaced in tests


def ask(messages, check, restate, acc, max_tokens):
    """One call plus one retry with a restated format. Returns (text, parsed or None, finish)."""
    res = CALL(messages, max_tokens)
    if '_error' in res:
        acc['error'] = res['_error']
        return '', None, 'error'
    for k in ('prompt_tokens', 'completion_tokens'):
        acc[k] = acc.get(k, 0) + res['usage'].get(k, 0)
    text = res['choices'][0]['message']['content']; finish = res['choices'][0]['finish_reason']
    parsed = check(text) if finish != 'length' else None
    if parsed is None:
        acc['retried'] = True
        res2 = CALL(messages + [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': restate}], max_tokens)
        if '_error' not in res2:
            for k in ('prompt_tokens', 'completion_tokens'):
                acc[k] = acc.get(k, 0) + res2['usage'].get(k, 0)
            acc.setdefault('first_texts', []).append(text)
            text = res2['choices'][0]['message']['content']; finish = res2['choices'][0]['finish_reason']
            parsed = check(text) if finish != 'length' else None
    return text, parsed, finish


def extract(unit, max_tokens):
    t0 = time.time(); parts = []; usage = {}
    for part in unit['parts']:
        acc = {}
        restate = L.EXTRACT_RESTATE.format(ids=', '.join(unit['ids']), facts='|'.join(f'"{f}"' for f in L.FACTS),
                                           a=part['a'], b=part['b'])
        text, facts, finish = ask(part['messages'], lambda t: L.valid_facts(t, unit['ids'], part['a'], part['b']),
                                  restate, acc, max_tokens)
        parts.append(dict(a=part['a'], b=part['b'], facts=facts, text=text, finish=finish,
                          retried=bool(acc.get('retried')), **({'error': acc['error']} if 'error' in acc else {})))
        for k in ('prompt_tokens', 'completion_tokens'):
            usage[k] = usage.get(k, 0) + acc.get(k, 0)
    return dict(qid=unit['qid'], W=unit['W'], ids=unit['ids'], parts=parts, usage=usage,
                latency=round(time.time() - t0, 1), prompt_version=unit['prompt_version'])


def decide(plan, facts_row, max_tokens):
    t0 = time.time()
    row = dict(custom_id=plan['custom_id'], qid=plan['qid'], cond=plan['cond'], W=plan['W'], arm=plan['arm'],
               prompt_version=plan['prompt_version'])
    missing = sum(p['facts'] is None for p in facts_row['parts'])
    if missing:
        row['invalid_parts'] = missing  # counted by the analysis as invalid_intermediate
    if missing == len(facts_row['parts']):
        row.update(text='', finish='error', error='extraction_failed', latency=0.0, retried=False,
                   usage=dict(prompt_tokens=0, completion_tokens=0))
        return row
    acc = {}
    text, _, finish = ask(L.decision_messages(plan, L.render_notes(plan['ids'], facts_row['parts'])),
                          lambda t: valid_answer(t, plan['ids'], plan['W']),
                          RESTATE.format(ids=', '.join(plan['ids']), W=plan['W']), acc, max_tokens)
    row.update(text=text, finish=finish, latency=round(time.time() - t0, 1), retried=bool(acc.get('retried')),
               usage=dict(prompt_tokens=acc.get('prompt_tokens', 0), completion_tokens=acc.get('completion_tokens', 0)),
               extraction_usage=facts_row['usage'])
    if acc.get('first_texts'):
        row['first_texts'] = acc['first_texts']
    if 'error' in acc:
        row['error'] = acc['error']
    return row


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass  # an interrupted last line; that item is redone
    return rows


def run(arms_dir, out_dir, workers=2, limit=None, extract_tokens=1024, decision_tokens=1024):
    units = read_jsonl(arms_dir / 'extract_units.jsonl')
    plans = read_jsonl(arms_dir / 'decision_plans.jsonl')
    if not units or not plans:
        raise SystemExit('No extraction units or decision plans; run make_arms.py with arm 1 or 1+4 first')
    lock = threading.Lock()
    facts_path = out_dir / 'facts.jsonl'
    have = {r['qid']: r for r in read_jsonl(facts_path)}
    todo = [u for u in units if u['qid'] not in have][:limit]
    print(f'extraction: {len(have)} done, {len(todo)} to do', flush=True)
    t0 = time.time(); n = [0]

    def one_extract(unit):
        row = extract(unit, extract_tokens)
        with lock:
            with facts_path.open('a') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            have[row['qid']] = row; n[0] += 1
            if n[0] % 10 == 0 or n[0] == len(todo):
                print(f'extraction {n[0]}/{len(todo)}, {time.time() - t0:.0f}s', flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one_extract, todo))

    outputs = {}
    for arm in sorted({p['arm'] for p in plans}):
        path = out_dir / f'out_arm-{arm}.jsonl'
        outputs[arm] = (path, {r['custom_id'] for r in read_jsonl(path)})
    ready = [p for p in plans if p['qid'] in have and p['custom_id'] not in outputs[p['arm']][1]][:limit]
    print(f'decisions: {len(ready)} to do', flush=True)
    t0 = time.time(); n = [0]

    def one_decide(plan):
        row = decide(plan, have[plan['qid']], decision_tokens)
        with lock:
            with outputs[plan['arm']][0].open('a') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            n[0] += 1
            if n[0] % 10 == 0 or n[0] == len(ready):
                print(f'decisions {n[0]}/{len(ready)}, {time.time() - t0:.0f}s', flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one_decide, ready))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--limit', type=int, help='at most this many new extractions and decisions (pilot)')
    ap.add_argument('--extract-max-tokens', type=int, default=1024)
    ap.add_argument('--decision-max-tokens', type=int, default=1024)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    run(a.arms_dir, a.out_dir, a.workers, a.limit, a.extract_max_tokens, a.decision_max_tokens)


if __name__ == '__main__':
    main()
