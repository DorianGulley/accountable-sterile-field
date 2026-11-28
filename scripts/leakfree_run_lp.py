"""VM runner for the Qwen trained-layer experiment: the kit's C4 call (unchanged prompt, greedy, seed 2026,
max_tokens 1024, same retry) with token log-probabilities switched on, followed by four yes/no probes per person.

Copied from the kit's vm/run_units.py (first_obj, valid, RESTATE, intro, ask/retry flow are verbatim); the kit file
itself is not modified. Additions:
  * every call sends logprobs=true, top_logprobs=20 (does not change greedy decoding);
  * class_probs: for each person, the probability Qwen put on A-E at the class letter of the scored answer
    (for 32 s windows the part-4 answer; part_class_probs keeps parts 1-4);
  * probes: right after a window's C4 call, one call per person with the SAME system prompt, frames and
    zone/phase context (so vLLM's prefix cache reuses the image prefill) and a question listing four yes/no
    conditions written from the kit's own class definitions. p_yes per condition from the answer token.
    32 s windows: one probe per part (part frames + context).
No labels or classifier outputs are in any request.
usage: MODEL_ID=Qwen/Qwen3-VL-8B-Instruct python3 leakfree_run_lp.py requests.jsonl out.jsonl [workers=2] [limit]
"""
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = 'http://localhost:8000/v1/chat/completions'
TOP = 20
LETTERS = 'ABCDE'


# ---- verbatim from the kit's run_units.py -------------------------------------------------------------------
def first_obj(text):
    i = text.find('{')
    if i < 0: return None  # noqa: E701
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == '{'; depth -= text[j] == '}'  # noqa: E702
        if depth == 0: break  # noqa: E701
    try: return json.loads(text[i:j + 1])  # noqa: E701
    except Exception: return None  # noqa: E701


def valid(text, ids, W):
    d = first_obj(text)
    if not isinstance(d, dict) or set(d) != set(ids): return None  # noqa: E701
    for v in d.values():
        if not isinstance(v, dict) or v.get('class') not in list('ABCDE'): return None  # noqa: E701
        a, b = v.get('start_s'), v.get('end_s'); num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)  # noqa: E702,E731
        if not ((a is None and b is None) if v['class'] == 'E' else (num(a) and num(b) and 0 <= a < b <= W)): return None  # noqa: E701
    return d


RESTATE = ('Your answer did not follow the required format. Respond with JSON only, one key per labeled person ({ids}); each value is an object '
           '{{"class": "A"|"B"|"C"|"D"|"E", "start_s": number or null, "end_s": number or null}}; for A-D give start_s < end_s between 0 and {W}, for E give null.')


def intro(j, a, b, prev):
    if prev is None:
        return {'type': 'text', 'text': f'This is part 1 of 4 (seconds {a:g} to {b:g} of the clip). Answer for the clip as far as you have seen it; the later parts will be shown after your answer.'}
    return {'type': 'text', 'text': (f'Part {j} of 4 (seconds 0 to {a:g}) was already analysed. Your answer after those parts was:\n{json.dumps(prev, ensure_ascii=False)}\n'
            f'Now you see part {j + 1} of 4 (seconds {a:g} to {b:g}). Update the answer so that it covers the whole clip from 0 to {b:g} seconds, using this part together with your earlier answer. '
            'Keep the earlier answer where this part does not change it; if a behavior that started earlier continues here, extend its end time.')}
# -------------------------------------------------------------------------------------------------------------


PROBE = ('Now answer four yes/no questions about {p} only. Answer "yes" if it happens at any time in this clip, otherwise "no".\n'
         'A) Is {p}\'s back turned toward a sterile zone within one foot?\n'
         'B) Does {p}, while in an unsterile zone, or a body part of {p}, come within one foot of a sterile zone without contact?\n'
         'C) Does {p}, while in an unsterile zone, enter or touch a sterile zone?\n'
         'D) While passing another person within one foot, does {p}\'s front face that person\'s back?\n'
         'Respond with compact JSON only, no spaces, for example: {{"A":"no","B":"yes","C":"no","D":"no"}}')
PROBE_RESTATE = 'Respond with compact JSON only, no spaces: {"A":"yes"|"no","B":"yes"|"no","C":"yes"|"no","D":"yes"|"no"}'


def call(model, m, max_tokens=1024):
    body = json.dumps(dict(model=model, messages=m, temperature=0.0, max_tokens=max_tokens, seed=2026, logprobs=True, top_logprobs=TOP)).encode()
    err = None
    for _ in range(3):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(URL, body, {'Content-Type': 'application/json'}), timeout=1800))
        except Exception as e:  # noqa: BLE001
            err = {'_error': str(e)[:300]}
            time.sleep(5)
    return err


def token_table(res):
    """[(start_char, token, {alt_token: prob})] for the response content, or None if tokens do not rebuild it."""
    ch = res['choices'][0]
    content = ch['message']['content'] or ''
    lp = (ch.get('logprobs') or {}).get('content') or []
    out, pos = [], 0
    for t in lp:
        alts = {}
        for a in t.get('top_logprobs') or []:
            alts[a['token']] = alts.get(a['token'], 0.0) + float(2.718281828459045 ** a['logprob'])
        out.append((pos, t['token'], alts))
        pos += len(t['token'])
    joined = ''.join(x[1] for x in out)
    # the stop token (e.g. <|im_end|>) is reported as a final token but is not part of the content
    return out if joined == content or (joined.startswith(content) and joined[len(content):].startswith('<|')) else None


def dist_at(table, off, choices):
    """Probability mass on each choice for the character at offset `off` of the content.
    An alternative token counts for a choice if it shares the chosen token's prefix up to that character and its
    next character is the choice's first character (choices must differ in their first character)."""
    for start, tok, alts in table:
        if start <= off < start + len(tok):
            k = off - start
            pre = tok[:k]
            m = {c: 0.0 for c in choices}
            first = {c[0].lower(): c for c in choices}
            for a, p in alts.items():
                if a[:k] == pre and len(a) > k and a[k].lower() in first:
                    m[first[a[k].lower()]] += p
            s = sum(m.values())
            return {c: (v / s if s else None) for c, v in m.items()}, round(s, 4)
    return None, 0.0


CLASS_RE = re.compile(r'"(P\d+)"\s*:\s*\{\s*"class"\s*:\s*"')
ANS_RE = re.compile(r'"([ABCD])"\s*:\s*"')


def class_probs(res):
    table = token_table(res)
    if table is None:
        return None
    text = res['choices'][0]['message']['content']
    out = {}
    for m in CLASS_RE.finditer(text):
        d, mass = dist_at(table, m.end(), LETTERS)
        out[m.group(1)] = dict(p=d, mass=mass)
    return out


def probe_probs(res):
    table = token_table(res)
    if table is None:
        return None
    text = res['choices'][0]['message']['content']
    out = {}
    for m in ANS_RE.finditer(text):
        d, mass = dist_at(table, m.end(), ['yes', 'no'])
        out[m.group(1)] = dict(p_yes=(d or {}).get('yes'), mass=mass, ans=text[m.end():m.end() + 3].strip('"'))
    return out


def probe_valid(text):
    d = first_obj(text)
    return isinstance(d, dict) and set(d) == set('ABCD') and all(v in ('yes', 'no') for v in d.values())


def main():
    REQ, OUT = sys.argv[1], sys.argv[2]
    WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
    MODEL = os.environ['MODEL_ID']

    def ask(msgs, ids, W, acc):
        res = call(MODEL, msgs)
        if '_error' in res: acc['error'] = res['_error']; return '', None, 'error', None  # noqa: E701,E702
        for k in ('prompt_tokens', 'completion_tokens'): acc[k] = acc.get(k, 0) + res['usage'].get(k, 0)  # noqa: E701
        txt = res['choices'][0]['message']['content']; d = valid(txt, ids, W)  # noqa: E702
        if d is None:
            acc['retried'] = True
            res2 = call(MODEL, msgs + [{'role': 'assistant', 'content': txt}, {'role': 'user', 'content': RESTATE.format(ids=', '.join(ids), W=W)}])
            if '_error' not in res2:
                for k in ('prompt_tokens', 'completion_tokens'): acc[k] = acc.get(k, 0) + res2['usage'].get(k, 0)  # noqa: E701
                acc.setdefault('first_texts', []).append(txt); txt = res2['choices'][0]['message']['content']; d = valid(txt, ids, W); res = res2  # noqa: E702
        return txt, d, res['choices'][0]['finish_reason'], class_probs(res)

    def probe(system, prefix, p, acc):
        msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prefix + [{'type': 'text', 'text': PROBE.format(p=p)}]}]
        res = call(MODEL, msgs, max_tokens=64)
        if '_error' in res:
            return dict(error=res['_error'])
        acc['probe_prompt_tokens'] = acc.get('probe_prompt_tokens', 0) + res['usage'].get('prompt_tokens', 0)
        acc['probe_cached_tokens'] = acc.get('probe_cached_tokens', 0) + ((res['usage'].get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
        txt = res['choices'][0]['message']['content']
        retried = False
        if not probe_valid(txt):
            retried = True
            r2 = call(MODEL, msgs + [{'role': 'assistant', 'content': txt}, {'role': 'user', 'content': PROBE_RESTATE}], max_tokens=64)
            if '_error' not in r2:
                res, txt = r2, r2['choices'][0]['message']['content']
        return dict(text=txt, valid=probe_valid(txt), retried=retried, probs=probe_probs(res))

    done = set(json.loads(line)['custom_id'] for line in open(OUT)) if os.path.exists(OUT) else set()
    reqs = [json.loads(line) for line in open(REQ)]
    reqs = [r for r in reqs if r['custom_id'] not in done][:LIMIT]
    lock, t0, n = threading.Lock(), time.time(), [0]

    def one(r):
        t = time.time(); acc = {}; row = dict(custom_id=r['custom_id'], qid=r['qid'], cond=r['cond'], W=r['W'])  # noqa: E702
        pids = r.get('probe_ids', r['ids'])
        if r['kind'] == 'single':
            txt, d, fin, cp = ask(r['messages'], r['ids'], r['W'], acc)
            row.update(text=txt, finish=fin, class_probs=cp)
            system, user = r['messages'][0]['content'], r['messages'][1]['content']
            prefix = user[:-1]  # frames + phase/zone context; drop only the C4 question
            row['probes'] = {p: probe(system, prefix, p, acc) for p in pids}
        else:
            prev = None; texts = []; invalid_parts = 0; parts_cp = []; parts_pr = []  # noqa: E702
            for j, ch in enumerate(r['chunks']):
                user = ch['frames'] + r['ctx'] + [intro(j, ch['a'], ch['b'], prev), {'type': 'text', 'text': r['question']}]
                msgs = [{'role': 'system', 'content': ch['system']}, {'role': 'user', 'content': user}]
                txt, d, fin, cp = ask(msgs, r['ids'], 32, acc); texts.append(txt); parts_cp.append(cp)  # noqa: E702
                parts_pr.append({p: probe(ch['system'], ch['frames'] + r['ctx'], p, acc) for p in pids})
                if d is None: invalid_parts += 1  # noqa: E701
                else: prev = {p: {'class': v['class'], 'start_s': v['start_s'], 'end_s': v['end_s']} for p, v in d.items()}  # noqa: E701
                if prev is None: prev = {p: {'class': 'E', 'start_s': None, 'end_s': None} for p in r['ids']}  # noqa: E701
            row.update(text=texts[-1], finish=fin, chunk_texts=texts, invalid_parts=invalid_parts, class_probs=parts_cp[-1],
                       part_class_probs=parts_cp, probes=parts_pr)
        row.update(latency=round(time.time() - t, 1), retried=bool(acc.get('retried')),
                   usage=dict(prompt_tokens=acc.get('prompt_tokens', 0), completion_tokens=acc.get('completion_tokens', 0),
                              probe_prompt_tokens=acc.get('probe_prompt_tokens', 0), probe_cached_tokens=acc.get('probe_cached_tokens', 0)))
        if acc.get('first_texts'): row['first_texts'] = acc['first_texts']  # noqa: E701
        if 'error' in acc: row['error'] = acc['error']  # noqa: E701
        with lock:
            open(OUT, 'a').write(json.dumps(row, ensure_ascii=False) + '\n'); n[0] += 1  # noqa: E702
            if n[0] % 10 == 0 or n[0] == len(reqs): print(f'{n[0]}/{len(reqs)} done, {time.time() - t0:.0f}s', flush=True)  # noqa: E701

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, reqs))


if __name__ == '__main__':
    main()
