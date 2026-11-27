"""Uniform person detection for the leak-free benchmark (RT-DETR R50, COCO person class).

Reads RUN/frames_manifest.jsonl, writes RUN/detections.jsonl (resumable): one row per stored frame,
boxes in original 3840x2160 coordinates with scores. No supplied boxes or labels are read.
Run with .venv-pose.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, RTDetrForObjectDetection

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402

MODEL = 'PekingU/rtdetr_r50vd'
MIN_SCORE = 0.30  # keep low; tracking applies the operating threshold


def main(limit, batch):
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = RTDetrForObjectDetection.from_pretrained(MODEL).to(dev).eval()
    person = next(int(k) for k, v in model.config.id2label.items() if v == 'person')
    out_path = C.RUN / 'detections.jsonl'
    done = {r['file'] for r in C.readrows(out_path)} if out_path.exists() else set()
    files = [r['file'] for r in C.readrows(C.RUN / 'frames_manifest.jsonl') if r['file'] not in done]
    if limit:
        files = files[:limit]
    sx = C.SRC_W / C.STORE_W
    with out_path.open('a') as out:
        for i in range(0, len(files), batch):
            part = files[i:i + batch]
            ims = [Image.open(C.RUN / f).convert('RGB') for f in part]
            inp = proc(images=ims, return_tensors='pt').to(dev)
            with torch.no_grad():
                o = model(**inp)
            res = proc.post_process_object_detection(o, threshold=MIN_SCORE, target_sizes=[(im.height, im.width) for im in ims])
            for f, r in zip(part, res):
                boxes = [[round(float(v) * sx, 1) for v in b] + [round(float(s), 3)]
                         for b, s, lab in zip(r['boxes'], r['scores'], r['labels']) if int(lab) == person]
                s, fr = f.split('/')[1], int(Path(f).stem)
                out.write(json.dumps(dict(file=f, session=s, frame=fr, boxes=boxes)) + '\n')
            out.flush()
            if i // batch % 50 == 0:
                print(f'{i + len(part)}/{len(files)}', flush=True)
    print('done', MODEL)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--limit', type=int, default=0)
    a.add_argument('--batch', type=int, default=8)
    x = a.parse_args()
    main(x.limit, x.batch)
