"""Resolution ablation for VLM physical-fact extraction (local, no labels).

Same local model (MLX Qwen3-VL-4B-Instruct 4-bit), same prompt, same marked crop;
only the pixel resolution sent to the model differs:
  low  = 512x288   (the run-006 context-image size)
  high = 1536x864  (resampled from native 4K)
Queries cover every baseline zone fact key (person, table, frame) and every
unordered pair-frame of the baseline pair facts. Raw responses are appended to
RUN/vlm/responses.jsonl (resumable) with image SHA256 and prompt SHA256.
Run with .venv-mlx.
"""
import argparse
import hashlib
import io
import json
import math
import re
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'mlx-community/Qwen3-VL-4B-Instruct-4bit'
SIZES = {'low': (512, 288), 'high': (1536, 864)}
ZONE_PROMPT = (
    'This is one frame from a fixed camera in an operating room. One person is outlined in RED and one '
    'surface is outlined in YELLOW. Answer only about the RED person relative to the YELLOW surface at this moment.\n'
    '1. orientation: which side of the red person\'s torso faces the yellow surface? One of "front", "back", "side", "unclear".\n'
    '2. within_one_foot: is the closest part of the red person\'s body within about one foot (30 cm) of the yellow surface, '
    'judging real 3D distance rather than overlap in the picture? One of "yes", "no", "unclear".\n'
    '3. contact: is the red person touching the yellow surface or items on it? One of "yes", "no", "unclear".\n'
    'Respond with JSON only: {"orientation": "...", "within_one_foot": "...", "contact": "..."}')
PAIR_PROMPT = (
    'This is one frame from a fixed camera in an operating room. One person is outlined in RED and another in BLUE. '
    'Answer about these two people at this moment, judging real 3D positions rather than overlap in the picture.\n'
    '1. red_front_to_blue_back: is the front of the red person facing the back of the blue person? "yes", "no" or "unclear".\n'
    '2. blue_front_to_red_back: is the front of the blue person facing the back of the red person? "yes", "no" or "unclear".\n'
    '3. within_one_foot: are their bodies within about one foot (30 cm) of each other? "yes", "no" or "unclear".\n'
    'Respond with JSON only: {"red_front_to_blue_back": "...", "blue_front_to_red_back": "...", "within_one_foot": "..."}')


def rect_for(boxes):
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w = min(3840, max(1536, math.ceil(max(x1 - x0 + 160, (y1 - y0 + 160) * 16 / 9))))
    h = round(w * 9 / 16)
    left = max(0, min(3840 - w, round((x0 + x1 - w) / 2)))
    top = max(0, min(2160 - h, round((y0 + y1 - h) / 2)))
    return [left, top, left + w, top + h]


def render(frame_path, rect, marks, size):
    im = Image.open(frame_path).convert('RGB').crop(rect)
    d = ImageDraw.Draw(im)
    lw = max(4, round((rect[2] - rect[0]) / 160))
    for box, color in marks:
        d.rectangle([box[0] - rect[0], box[1] - rect[1], box[2] - rect[0], box[3] - rect[1]], outline=color, width=lw)
    im = im.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    return im, hashlib.sha256(buf.getvalue()).hexdigest()


def jobs(run):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import gold_guided_diagnostics as D  # baseline fact keys only
    tracks = {}
    for name in ('tracks.json', 'tracks_ext.json'):
        if (run / name).exists():
            tracks.update({c['qid']: c for c in json.loads((run / name).read_text())['clips']})
    nodes = json.loads((D.PHYSICAL / 'workspace_nodes.json').read_text())
    tables = {(q, n['id']): n['box'] for q, v in nodes.items() for n in v}
    tb = {(q, p['id'], b['n']): b['box'] for q, c in tracks.items() for p in c['people'] for b in p['boxes']}
    qids = [q for q in D.DEV_QIDS + D.EXT_QIDS if q in tracks and q in {m['qid'] for m in json.loads((D.PHYSICAL / 'focused_manifest.json').read_text())}]
    seen = set()
    for f in D.baseline_facts(qids=qids):
        q, n = f['qid'], f['n']
        frame = ROOT / next(x['file'] for x in tracks[q]['frames'] if x['n'] == n)
        if f['kind'] == 'zone':
            pb = tb.get((q, f['person'], n))
            if pb is None:
                continue
            yield dict(key=f"zone|{q}|{f['person']}|{f['target']}|{n}", kind='zone', frame=frame,
                       marks=[(pb, (255, 0, 0)), (tables[q, f['target']], (255, 230, 0))], prompt=ZONE_PROMPT)
        else:
            a, b = sorted([f['person'], f['target']])
            k = f'pair|{q}|{a}|{b}|{n}'
            if k in seen or (q, a, n) not in tb or (q, b, n) not in tb:
                continue
            seen.add(k)
            yield dict(key=k, kind='pair', frame=frame, marks=[(tb[q, a, n], (255, 0, 0)), (tb[q, b, n], (0, 90, 255))], prompt=PAIR_PROMPT)


def main(run, limit):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    out_dir = run / 'vlm'
    out_dir.mkdir(exist_ok=True)
    path = out_dir / 'responses.jsonl'
    done = {(r['key'], r['resolution']) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    model, processor = load(MODEL)
    tmp = out_dir / 'tmp.png'
    count = 0
    with path.open('a') as out:
        for j in jobs(run):
            rect = rect_for([m[0] for m in j['marks']])
            for res, size in SIZES.items():
                if (j['key'], res) in done:
                    continue
                im, digest = render(j['frame'], rect, j['marks'], size)
                im.save(tmp)
                prompt = apply_chat_template(processor, model.config, j['prompt'], num_images=1)
                t = time.time()
                r = generate(model, processor, prompt, [str(tmp)], max_tokens=80, temperature=0.0, verbose=False)
                text = getattr(r, 'text', r)
                out.write(json.dumps(dict(key=j['key'], kind=j['kind'], resolution=res, size=size, rect=rect, image_sha256=digest,
                                          prompt_sha256=hashlib.sha256(j['prompt'].encode()).hexdigest(), model=MODEL,
                                          seconds=round(time.time() - t, 2), text=text)) + '\n')
                out.flush()
            count += 1
            if limit and count >= limit:
                break
    print('done', count)


def parse(text):
    m = re.search(r'\{.*\}', text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    a.add_argument('--limit', type=int, default=0)
    x = a.parse_args()
    main(x.run.resolve(), x.limit)
