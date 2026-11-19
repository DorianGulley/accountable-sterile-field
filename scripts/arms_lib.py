"""Prompts and helpers for the improvement arms; standard library only.

Arms (model weights, decoding and frames stay as in the baseline):
  "4"    grounded context: the condition's context lines are kept, framed as position
         information and followed by fixed rules for using them. One call, as in the baseline.
  "1"    evidence first: a context-free extraction call writes per-person observations,
         then a text-only decision call reads them with the condition's ORIGINAL context.
  "1+4"  the same shared extraction, then a decision call with the GROUNDED context.

The kit's builder output (requests_qwen.jsonl) is the only input. The kit is never modified.
"""
import copy
import hashlib
import json
import math
import re

ARMS = ('1', '4', '1+4')
EVIDENCE_ARMS = ('1', '1+4')
CONTEXT_CONDITIONS = ('C1', 'C2', 'C3', 'C4', 'C4g')
FACTS = ('back_to_sterile', 'near_sterile', 'touch_sterile', 'enter_sterile', 'pass')
SEEN = ('yes', 'unknown')
FRONT_TO_BACK = ('yes', 'no', 'unknown')

GROUNDED_HEADER = ('Context for this clip. It describes where each labeled person is; '
                   'it does not describe what anyone does.')
GROUNDED_RULES = {
    'frames': (
        'How to use this context:\n'
        '- Being in or next to a sterile zone is normal for scrubbed staff and is not a violation by itself. '
        'A context line alone never justifies A, B, C or D.\n'
        '- Choose A, B, C or D for a person only when the frames show that person doing the behavior in the option. '
        'Use the zone lines only to tell whether a person is in a sterile or an unsterile zone, which options B and C depend on.\n'
        '- If a zone line shows a person moving from an unsterile zone into a sterile zone, check the frames at those times '
        'for option C; the move counts only if the frames show it.'),
    'notes': (
        "How to use this context:\n"
        "- Being in or next to a sterile zone is normal for scrubbed staff and is not a violation by itself. "
        "A context line alone never justifies A, B, C or D.\n"
        "- Choose A, B, C or D for a person only when the observer's notes describe that person doing the behavior in the option. "
        "Use the zone lines only to tell whether a person is in a sterile or an unsterile zone, which options B and C depend on.\n"
        "- If a zone line shows a person moving from an unsterile zone into a sterile zone, check the observer's notes at those times "
        "for option C; the move counts only if the notes describe it."),
}

EXTRACT = (
    'Do not classify violations yet. First write down what you can SEE each labeled person do in these frames.\n\n'
    'Report only these observations:\n'
    '- back_to_sterile: the person\'s back is turned toward a sterile area (the draped patient, the back table, '
    'the Mayo stand, or other sterile drapes and instruments) within one foot of it\n'
    '- near_sterile: the person or one of their body parts comes within one foot of a sterile area without touching it\n'
    '- touch_sterile: the person touches or reaches into a sterile area\n'
    '- enter_sterile: the person moves into a sterile area from outside it\n'
    '- pass: the person passes within one foot of another labeled person; give "with" (the other label) and '
    '"front_to_back": "yes" if one person\'s front faces the other person\'s back, "no" if they pass back to back '
    'or face to face, "unknown" if you cannot tell\n\n'
    'For each observation give "seen": "yes" if it is clearly visible, or "unknown" if it may be happening but you '
    'cannot tell (for example the person is hidden or too small). Leave out anything that does not happen. '
    'Give start_s and end_s in seconds on the timestamps shown before the frames (start_s smaller than end_s, '
    'both between {a:g} and {b:g}).\n\n'
    'Labeled persons in these frames: {ids}\n\n'
    'Respond with JSON only, one key per labeled person, with an empty list for a person with no observations, for example:\n'
    '{{"P1": [], "P2": [{{"fact": "back_to_sterile", "seen": "yes", "start_s": {ex1}, "end_s": {ex2}}}, '
    '{{"fact": "pass", "with": "P1", "front_to_back": "unknown", "seen": "yes", "start_s": {ex1}, "end_s": {ex2}}}]}}')
EXTRACT_RESTATE = (
    'Your answer did not follow the required format. Respond with JSON only, one key per labeled person ({ids}); '
    'each value is a list (possibly empty) of objects {{"fact": one of {facts}, "seen": "yes"|"unknown", '
    '"start_s": number, "end_s": number}}, with start_s < end_s between {a:g} and {b:g}; '
    'a "pass" object also has "with" (another label) and "front_to_back": "yes"|"no"|"unknown".')

DECISION_SYSTEM = (
    'You are an expert observer of sterile technique in an orthopedic operating room.\n'
    'You will not see the video. An observer watched a {W}-second clip recorded by a fixed wall camera, in which every '
    'person was outlined with a colored box and labeled P1, P2, ... The observer wrote down what each labeled person '
    'visibly did, without judging violations. Times are seconds from the start of the clip.')
DECISION_GUIDE = (
    "Use the observer's notes as your evidence about what happened. A note marked unknown means the observer "
    'could not tell; weigh it together with the other notes and the context, and choose a violation only if the '
    'evidence as a whole supports it. The timestamps mentioned in the question are the times used in the notes.')

PROMPT_VERSION = hashlib.sha256('\x00'.join(
    [GROUNDED_HEADER, *GROUNDED_RULES.values(), EXTRACT, EXTRACT_RESTATE, DECISION_SYSTEM, DECISION_GUIDE]
).encode()).hexdigest()[:12]


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---------- reading the kit's units ----------

def frame_pairs(content):
    """Leading (timestamp text, image) pairs of a user content list, as in the kit's to_unit()."""
    i = 0
    while (i + 1 < len(content) and content[i].get('type') == 'text'
           and content[i]['text'].startswith('<t=') and content[i + 1].get('type') == 'image_url'):
        i += 2
    return i


def context_items(unit):
    """The unit's context text items (empty for C0)."""
    if unit['kind'] == 'single':
        content = unit['messages'][1]['content']
        return content[frame_pairs(content):-1]
    return unit['ctx']


def question_text(unit):
    return unit['messages'][1]['content'][-1]['text'] if unit['kind'] == 'single' else unit['question']


def system_text(unit, part=0):
    return unit['messages'][0]['content'] if unit['kind'] == 'single' else unit['chunks'][part]['system']


def system_suffix(unit, c0_unit):
    """Text the condition appends to the C0 system prompt (commentary for C4, guidelines for C4g)."""
    full, base = system_text(unit), system_text(c0_unit)
    if not full.startswith(base):
        raise ValueError(f'{unit["custom_id"]}: system prompt does not extend the C0 prompt')
    return full[len(base):]


# ---------- idea 4: grounded context ----------

def ground_context(text, evidence='frames'):
    """Keep every original context line; frame it as position information and add usage rules."""
    if evidence not in GROUNDED_RULES:
        raise ValueError('evidence must be "frames" or "notes"')
    lines = [line for line in text.split('\n') if line.strip()]
    phase = [l for l in lines if l.startswith('Surgical phase:')]
    people = [l for l in lines if re.match(r'P\d+:', l)]
    other = [l for l in lines if l not in phase and l not in people]
    if other:
        raise ValueError('Unexpected context line: ' + other[0])
    out = [GROUNDED_HEADER, *phase]
    if people:
        out += ['Where each labeled person is during the clip:', *('- ' + l for l in people)]
    out.append(GROUNDED_RULES[evidence])
    return '\n'.join(out)


def grounded_unit(unit):
    """Arm 4: the kit unit with its context replaced by the grounded context."""
    items = context_items(unit)
    if not items:
        raise ValueError(f'{unit["custom_id"]}: arm 4 needs a condition with context (C1-C4g)')
    new = copy.deepcopy(unit)
    for item in context_items(new):
        item['text'] = ground_context(item['text'], 'frames')
    new['arm'] = '4'
    return new


# ---------- idea 1: extraction ----------

def extraction_unit(c0_unit):
    """One context-free extraction request per part (one part for 3 s and 8 s windows, four for 32 s)."""
    if c0_unit['cond'] != 'C0':
        raise ValueError('Extraction is built from the C0 unit')
    ids, W = c0_unit['ids'], c0_unit['W']
    if c0_unit['kind'] == 'single':
        content = c0_unit['messages'][1]['content']
        spans = [(0.0, float(W), c0_unit['messages'][0]['content'], content[:frame_pairs(content)])]
    else:
        spans = [(ch['a'], ch['b'], ch['system'], ch['frames']) for ch in c0_unit['chunks']]
    parts = []
    for a, b, system, frames in spans:
        ex1, ex2 = round(a + (b - a) * .4, 1), round(a + (b - a) * .85, 1)
        prompt = EXTRACT.format(a=a, b=b, ids=', '.join(ids), ex1=ex1, ex2=ex2)
        parts.append(dict(a=a, b=b, messages=[
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': copy.deepcopy(frames) + [{'type': 'text', 'text': prompt}]}]))
    return dict(qid=c0_unit['qid'], W=W, ids=ids, parts=parts, prompt_version=PROMPT_VERSION)


def first_obj(text):
    """First JSON object in a text, as the kit's runner does it."""
    i = text.find('{') if isinstance(text, str) else -1
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == '{'; depth -= text[j] == '}'
        if depth == 0:
            break
    try:
        return json.loads(text[i:j + 1])
    except ValueError:
        return None


def valid_facts(text, ids, a, b, tolerance=0.05):
    """Validated observations {person: [fact, ...]} or None. Times may round slightly past the part edge."""
    d = first_obj(text)
    if not isinstance(d, dict) or set(d) != set(ids):
        return None
    out = {}
    for person, items in d.items():
        if not isinstance(items, list):
            return None
        clean = []
        for f in items:
            if not isinstance(f, dict) or f.get('fact') not in FACTS or f.get('seen') not in SEEN:
                return None
            s, e = f.get('start_s'), f.get('end_s')
            if not (is_number(s) and is_number(e) and a - tolerance <= s < e <= b + tolerance):
                return None
            item = dict(fact=f['fact'], seen=f['seen'], start_s=max(a, s), end_s=min(b, e))
            if f['fact'] == 'pass':
                if f.get('with') not in ids or f.get('with') == person or f.get('front_to_back') not in FRONT_TO_BACK:
                    return None
                item.update({'with': f['with'], 'front_to_back': f['front_to_back']})
            clean.append(item)
        out[person] = clean
    return out


def render_notes(ids, parts):
    """Observer's notes as plain text. parts: [{a, b, facts or None}] in time order."""
    lines = ["Observer's notes:"]
    for part in parts:
        if len(parts) > 1:
            lines.append(f'Seconds {part["a"]:g} to {part["b"]:g}:')
        if part.get('facts') is None:
            lines.append('- The notes for this part are unavailable.')
            continue
        for p in ids:
            items = part['facts'].get(p, [])
            if not items:
                lines.append(f'- {p}: nothing noted')
                continue
            notes = []
            for f in sorted(items, key=lambda x: (x['start_s'], x['fact'])):
                what = f['fact']
                if what == 'pass':
                    what = f'pass with {f["with"]} (front to back: {f["front_to_back"]})'
                notes.append(f'{what}, seen: {f["seen"]}, {f["start_s"]:g}-{f["end_s"]:g} s')
            lines.append(f'- {p}: ' + '; '.join(notes))
    return '\n'.join(lines)


def decision_messages(plan, notes):
    """Text-only decision request: notes, then the condition's context (if any), then the original question."""
    user = [notes]
    if plan['context']:
        user.append(plan['context'])
    user += [DECISION_GUIDE, plan['question']]
    system = DECISION_SYSTEM.format(W=plan['W']) + plan['system_suffix']
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': [{'type': 'text', 'text': t} for t in user]}]


def decision_plan(unit, c0_unit, arm):
    """What a decision call for (window, condition, arm) needs, apart from the notes."""
    if arm not in EVIDENCE_ARMS:
        raise ValueError('Decision plans are for arms 1 and 1+4')
    texts = [item['text'] for item in context_items(unit)]
    if arm == '1+4':
        if not texts:
            raise ValueError(f'{unit["custom_id"]}: arm 1+4 needs a condition with context (C1-C4g)')
        texts = [ground_context(t, 'notes') for t in texts]
    return dict(custom_id=unit['custom_id'], qid=unit['qid'], cond=unit['cond'], W=unit['W'], ids=unit['ids'],
                arm=arm, context='\n'.join(texts), system_suffix=system_suffix(unit, c0_unit),
                question=question_text(unit), prompt_version=PROMPT_VERSION)


# ---------- development / test split by whole sessions ----------

def split_sessions(selection, dev_sessions, seed):
    """selection: [{qid, session, ...}] -> (dev qids, test qids). Whole sessions; reproducible with the seed."""
    import random
    sessions = sorted({row['session'] for row in selection})
    if type(dev_sessions) is not int or not 0 < dev_sessions < len(sessions):
        raise ValueError(f'dev_sessions must be between 1 and {len(sessions) - 1}')
    dev = set(random.Random(seed).sample(sessions, dev_sessions))
    return ([r['qid'] for r in selection if r['session'] in dev],
            [r['qid'] for r in selection if r['session'] not in dev])
