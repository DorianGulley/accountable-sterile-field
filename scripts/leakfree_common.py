"""Shared helpers for the leak-free benchmark (uniform detected tracks; no supplied boxes in method inputs)."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'notebooks/qwen_benchmark_runs/leakfree-benchmark-001'
# v1 benchmark tracks; a method variant may point LEAKFREE_TRACKS at its own tracks file (scored identically).
KIT = ROOT / 'notebooks/qwen_benchmark_runs/multiclass-physical-subset-006/kit'
PKL = KIT / 'data/inputs_full_min0.4.pkl'
DEV = ['S017', 'S035', 'S037', 'S041', 'S060']
CONF = ['S034', 'S040', 'S056', 'S061', 'S066']
# v2 (2026-11-26, fixed before any v2 detection or result): the other 35 sessions, sorted by breach count,
# paired, one of each pair to test by random.Random(2026) (odd one out to test). v1 confirmation was used once,
# so it joins training. Select with LEAKFREE_VERSION=v2 (default tracks file tracks_v2.json).
NEW_TRAIN = ['S011', 'S015', 'S016', 'S020', 'S031', 'S033', 'S044', 'S052', 'S053', 'S058', 'S062', 'S063',
             'S064', 'S065', 'S067', 'S071', 'S072']
NEW_TEST = ['S012', 'S013', 'S014', 'S018', 'S019', 'S032', 'S036', 'S038', 'S039', 'S042', 'S043', 'S054',
            'S055', 'S057', 'S059', 'S068', 'S069', 'S070']
VERSION = os.environ.get('LEAKFREE_VERSION', 'v1')
if VERSION == 'v2':
    DEV, CONF = DEV + CONF + NEW_TRAIN, NEW_TEST
STERILE = {'scrub', 'patient', 'mayo_stand', 'back_table'}
NAMES = {'mayo_stand': 'Mayo stand', 'back_table': 'back table'}
SRC_W, SRC_H, STORE_W, STORE_H = 3840, 2160, 1280, 720
TRACKS = RUN / os.environ.get('LEAKFREE_TRACKS', 'tracks_v2.json' if VERSION == 'v2' else 'tracks.json')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def zone_line(pid, frames_to_zone, s0):
    """Kit-style C3 line from {frame_index: zone} (run-length; segment end = last frame + 0.2 s)."""
    seq = sorted((int(f), z) for f, z in frames_to_zone.items())
    if not seq:
        return f'{pid}: zone unknown'
    segs = []
    for f, z in seq:
        t = (f - s0) / 5
        if segs and segs[-1][0] == z:
            segs[-1][2] = t + .2
        else:
            segs.append([z, t, t + .2])
    lab = lambda z: f"in the {NAMES.get(z, z)} zone [{'sterile' if z in STERILE else 'unsterile'}]"  # noqa: E731
    if len(segs) == 1:
        return f'{pid}: {lab(segs[0][0])}'
    return f'{pid}: ' + ', then '.join(f'{lab(z)} ({a:.1f}–{b:.1f} s)' for z, a, b in segs)


def windows(sessions):
    import pickle
    w = pickle.load(open(PKL, 'rb'))
    return {q: x for q, x in w.items() if x['session'] in sessions}


def readrows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
