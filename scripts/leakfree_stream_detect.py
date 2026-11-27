"""v2 sessions: stream 4K frames from the private bucket, detect people, delete the frames.

Byte-for-byte the same preprocessing as v1 (leakfree_frames.py + leakfree_detect.py): 4K -> 1280x720
LANCZOS -> JPEG q92 -> reload -> RT-DETR R50 (score >= 0.30, boxes scaled to 4K). Only the detections
and SHA256 manifests are kept, so disk use stays under ~0.5 GB. Resumable; appends to
RUN/detections.jsonl and RUN/frames_manifest.jsonl. Run with .venv-pose.
Usage: LEAKFREE_VERSION=v2 .venv-pose/bin/python scripts/leakfree_stream_detect.py [--sessions S011 ...]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402
import leakfree_frames as F  # noqa: E402

CHUNK = 120


def main(sessions, batch):
    import torch
    import leakfree_detect as D
    from transformers import AutoImageProcessor, RTDetrForObjectDetection
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    proc = AutoImageProcessor.from_pretrained(D.MODEL)
    model = RTDetrForObjectDetection.from_pretrained(D.MODEL).to(dev).eval()
    person = next(int(k) for k, v in model.config.id2label.items() if v == 'person')
    lst = C.RUN / 'v2_frames_needed.json'  # written by `.venv/bin/python scripts/leakfree_stream_detect.py --list` (needs pandas)
    need = [tuple(x) for x in json.loads(lst.read_text()) if x[0] in set(sessions)]
    det_p, man_p = C.RUN / 'detections.jsonl', C.RUN / 'frames_manifest.jsonl'
    done = {r['file'] for r in C.readrows(det_p)} if det_p.exists() else set()
    todo = [(s, f) for s, f in need if f'frames/{s}/{f}.jpg' not in done]
    print('frames', len(need), 'todo', len(todo), 'device', dev, flush=True)
    sx = C.SRC_W / C.STORE_W
    with det_p.open('a') as det, man_p.open('a') as man:
        for i in range(0, len(todo), CHUNK):
            part = todo[i:i + CHUNK]
            tmp = Path(tempfile.mkdtemp(prefix='stream_', dir=C.RUN))
            try:
                by = {}
                for s, f in part:
                    by.setdefault(s, []).append(f)
                for s, fs in by.items():
                    for attempt in range(3):
                        r = subprocess.run(['gcloud', 'storage', 'cp', '-q', '--project', 'accountable-sterile-field'] +
                                           [f'{F.BUCKET}/{s}/{s}_axis4_{f:06d}.jpg' for f in fs] + [str(tmp) + '/'])
                        if r.returncode == 0:
                            break
                    else:
                        raise RuntimeError(f'download failed for {s}')
                rows = []
                for s, f in part:
                    src, small = tmp / f'{s}_axis4_{f:06d}.jpg', tmp / f'{s}_{f}.jpg'
                    raw = hashlib.sha256(src.read_bytes()).hexdigest()
                    Image.open(src).convert('RGB').resize((C.STORE_W, C.STORE_H), Image.LANCZOS).save(small, quality=92)
                    src.unlink()
                    if s in C.NEW_TEST:  # keep the clean 512x288 frame for the zero-shot C4 reference (JPEG q95; v1 kept 1280x720)
                        d512 = C.RUN / 'frames512' / s
                        d512.mkdir(parents=True, exist_ok=True)
                        Image.open(small).convert('RGB').resize((512, 288), Image.LANCZOS).save(d512 / f'{f}.jpg', quality=95)
                    rows.append((f'frames/{s}/{f}.jpg', s, f, small, raw, hashlib.sha256(small.read_bytes()).hexdigest()))
                for j in range(0, len(rows), batch):
                    sub = rows[j:j + batch]
                    ims = [Image.open(r[3]).convert('RGB') for r in sub]
                    inp = proc(images=ims, return_tensors='pt').to(dev)
                    with torch.no_grad():
                        o = model(**inp)
                    res = proc.post_process_object_detection(o, threshold=D.MIN_SCORE, target_sizes=[(im.height, im.width) for im in ims])
                    for r, rr in zip(sub, res):
                        boxes = [[round(float(v) * sx, 1) for v in b] + [round(float(sc), 3)]
                                 for b, sc, lab in zip(rr['boxes'], rr['scores'], rr['labels']) if int(lab) == person]
                        man.write(json.dumps(dict(file=r[0], raw_sha256=r[4], sha256=r[5], stored=False)) + '\n')
                        det.write(json.dumps(dict(file=r[0], session=r[1], frame=r[2], boxes=boxes)) + '\n')
                det.flush()
                man.flush()
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            print(f'{min(i + CHUNK, len(todo))}/{len(todo)}', flush=True)
    print('done')


def write_list(sessions):
    w = C.windows(set(sessions))
    need = sorted({(x['session'], x['s0'] + k) for x in w.values() for k in range(x['N'])})
    (C.RUN / 'v2_frames_needed.json').write_text(json.dumps(need))
    print('listed', len(need))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--sessions', nargs='*', default=None)
    a.add_argument('--list', action='store_true')
    a.add_argument('--batch', type=int, default=8)
    x = a.parse_args()
    ss = x.sessions or (C.NEW_TRAIN + C.NEW_TEST)
    write_list(ss) if x.list else main(ss, x.batch)
