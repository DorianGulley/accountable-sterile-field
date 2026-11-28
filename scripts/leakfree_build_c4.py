"""Build zero-shot C4 requests for the leak-free benchmark, exactly as the course kit does, but from
our uniform tracks (RUN/tracks.json): our boxes/IDs drawn, our zone lines (C3 part of C4), the kit's
phase and reference commentary block, the kit's prompts, colors, font, 512x288 JPEG q85, chunking.

Only difference in imagery: the clean 512x288 frame is resized from our 1280x720 store instead of
the 4K original (both LANCZOS). Output: RUN/pkg/frames/<qid>/fNNN.jpg, RUN/pkg/requests_qwen.jsonl
with image URLs under file:///data/leakfree/pkg/frames (never the original /data/pkg).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402

sys.path.insert(0, str(C.KIT / 'build'))
import build_requests as BK  # noqa: E402  course kit builder (unchanged)
import prompts_v6 as P  # noqa: E402

V2 = C.VERSION == 'v2'  # v2: only the held-out test sessions; clean 512x288 frames were kept by leakfree_stream_detect.py
PKG = 'pkg_v2' if V2 else 'pkg'
PREFIX = f'file:///data/leakfree/{PKG}/frames'


def main(pkg_name=None, sessions=None):
    """Default: v1 -> pkg (all v1 windows); v2 -> pkg_v2 (test sessions). With --pkg/--sessions (v2 only): build those
    sessions' windows from RUN/frames512 into RUN/<pkg>/frames and RUN/<pkg>/requests_<session>.jsonl."""
    global PKG, PREFIX
    tracks = json.loads(C.TRACKS.read_text())['windows']
    if sessions:
        assert V2 and pkg_name
        PKG, PREFIX = pkg_name, f'file:///data/leakfree/{pkg_name}/frames'
        tracks = [t for t in tracks if t['session'] in set(sessions)]
    elif V2:
        tracks = [t for t in tracks if t['session'] in C.NEW_TEST]
    bj = json.loads((C.KIT / 'data/blocks_full.json').read_text())
    blocks = {q: bj['sets'][i] for q, i in bj['map'].items()}
    pkg = C.RUN / PKG
    (pkg / 'frames').mkdir(parents=True, exist_ok=True)
    units = []
    for t in tracks:
        q = t['qid']
        df = pd.DataFrame(t['boxes'], columns=['P', 'frame_index', 'x1', 'y1', 'x2', 'y2'])
        d = pkg / 'frames' / q
        d.mkdir(exist_ok=True)
        for k in range(t['N']):
            f = t['s0'] + k
            if V2:
                im = Image.open(C.RUN / 'frames512' / t['session'] / f'{f}.jpg').convert('RGB')
                assert im.size == (BK.W_PX, BK.H_PX)
            else:
                im = Image.open(C.RUN / 'frames' / t['session'] / f'{f}.jpg').convert('RGB').resize((BK.W_PX, BK.H_PX), Image.LANCZOS)
            clean = d / '_clean.png'
            im.save(clean)
            # BK.draw reads CLEAN/<session>/<frame>.png; reuse it via a one-frame shim directory.
            shim = pkg / '_clean' / t['session']
            shim.mkdir(parents=True, exist_ok=True)
            im.save(shim / f'{f}.png')
            BK.save_frame(BK.draw(str(pkg / '_clean'), dict(s0=t['s0'], session=t['session'], boxes=df), k), d / f'f{k:03d}.jpg', 'qwen')
            (shim / f'{f}.png').unlink()
            clean.unlink()
        b = blocks[q]
        m = P.build(dict(N=t['N'], W=t['W'], ids=t['ids']), 'C4', [''] * t['N'], dict(phase=t['phase'], c2={}, c3=t['c3']), b['cb'], b['cg'])
        k, user = 0, []
        for x in m[1]['content']:
            if x['type'] == 'input_image':
                user.append({'type': 'image_url', 'image_url': {'url': f'{PREFIX}/{q}/f{k:03d}.jpg'}})
                k += 1
            else:
                user.append({'type': 'text', 'text': x['text']})
        msgs = [{'role': 'system', 'content': m[0]['content']}, {'role': 'user', 'content': user}]
        units.append(BK.to_unit(dict(custom_id=f'{q}|C4', qid=q, cond='C4', W=t['W'], ids=t['ids']), msgs, t['W']))
    rq = pkg / (f'requests_{"_".join(sessions)}.jsonl' if sessions else 'requests_qwen.jsonl')
    rq.write_text(''.join(json.dumps(u, ensure_ascii=False) + '\n' for u in units))
    print('units', len(units), 'frames', sum(t['N'] for t in tracks), 'sha256', C.sha(rq))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--pkg')
    a.add_argument('--sessions', nargs='*')
    x = a.parse_args()
    main(x.pkg, x.sessions)
