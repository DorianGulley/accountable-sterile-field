"""Stage 1 candidate extractor: top-down 2D body keypoints on native 4K frames.

Reads only RUN/tracks.json (labels stripped) and the local source frames.
Runs ViTPose (COCO-17) on every supplied tracked person box in every one of
the 15 frames per clip, so keypoints are bound to the tracked identity by
construction. Writes RUN/pose/keypoints.jsonl plus a provenance receipt.
Run with the separate .venv-pose environment (torch + transformers).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, VitPoseForPoseEstimation

ROOT = Path(__file__).resolve().parents[1]


def main(run, model_id, pad, width=None, tracks_name='tracks.json', out_name=None):
    tracks = json.loads((run / tracks_name).read_text())
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    processor = AutoProcessor.from_pretrained(model_id)
    model = VitPoseForPoseEstimation.from_pretrained(model_id).to(device).eval()
    plus = 'plus' in model_id
    out_dir = run / (out_name or ('pose' if not width else f'pose_w{width}'))
    out_dir.mkdir(exist_ok=True)
    out = (out_dir / 'keypoints.jsonl').open('w')
    started = time.time()
    rows = 0
    for clip in tracks['clips']:
        for frame in clip['frames']:
            path = ROOT / frame['file']
            data = path.read_bytes()
            assert hashlib.sha256(data).hexdigest() == frame['sha256'], path
            image = Image.open(path).convert('RGB')
            scale = 1.0
            if width:  # resolution ablation: downscale, run, then map keypoints back to source pixels
                scale = width / image.size[0]
                image = image.resize((width, round(image.size[1] * scale)), Image.Resampling.LANCZOS)
            W, H = image.size
            people, boxes = [], []
            for p in clip['people']:
                b = next((x['box'] for x in p['boxes'] if x['n'] == frame['n']), None)
                if b is None:
                    continue
                src_box, b = b, [v * scale for v in b]
                w, h = b[2] - b[0], b[3] - b[1]
                x0, y0 = max(0, b[0] - pad * w), max(0, b[1] - pad * h)
                x1, y1 = min(W, b[2] + pad * w), min(H, b[3] + pad * h)
                people.append((p['id'], src_box))
                boxes.append([x0, y0, x1 - x0, y1 - y0])
            if not boxes:
                continue
            inputs = processor(image, boxes=[boxes], return_tensors='pt').to(device)
            if plus:
                inputs['dataset_index'] = torch.zeros(len(boxes), dtype=torch.long, device=device)
            with torch.no_grad():
                outputs = model(**inputs)
            results = processor.post_process_pose_estimation(outputs.to('cpu') if hasattr(outputs, 'to') else outputs, boxes=[boxes])[0]
            for (pid, b), r in zip(people, results):
                out.write(json.dumps(dict(qid=clip['qid'], person=pid, n=frame['n'], box=b,
                                          keypoints=[[round(float(x) / scale, 1), round(float(y) / scale, 1)] for x, y in r['keypoints'].tolist()],
                                          scores=[round(float(s), 4) for s in r['scores'].tolist()])) + '\n')
                rows += 1
        print(clip['qid'], 'done', rows, f'{time.time() - started:.0f}s', flush=True)
    out.close()
    receipt = dict(model=model_id, input_width=width or 3840, model_revision=getattr(model.config, '_commit_hash', None), device=device, pad=pad,
                   tracks_sha256=hashlib.sha256((run / tracks_name).read_bytes()).hexdigest(), tracks_file=tracks_name,
                   keypoints_sha256=hashlib.sha256((out_dir / 'keypoints.jsonl').read_bytes()).hexdigest(),
                   rows=rows, seconds=round(time.time() - started, 1), torch=torch.__version__,
                   extractor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   inputs=f'source frames resized to width {width or 3840}; supplied tracked boxes; no labels')
    (out_dir / 'receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps(receipt, indent=1))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    a.add_argument('--model', default='usyd-community/vitpose-plus-large')
    a.add_argument('--pad', type=float, default=0.1)
    a.add_argument('--width', type=int, default=None, help='downscale frames to this width (resolution ablation)')
    a.add_argument('--tracks', default='tracks.json')
    a.add_argument('--out-dir', default=None)
    x = a.parse_args()
    main(x.run.resolve(), x.model, x.pad, x.width, x.tracks, x.out_dir)
