"""Stream source frames for the leak-free benchmark from the private bucket; keep 1280x720 copies.

Resumable. Raw 4K files are deleted after resizing; raw and stored SHA256 go to RUN/frames_manifest.jsonl.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakfree_common as C  # noqa: E402

BUCKET = 'gs://bucket-surgery-students-qwen/frames'


def resize(job):
    src, dst = job
    raw = hashlib.sha256(Path(src).read_bytes()).hexdigest()
    Image.open(src).convert('RGB').resize((C.STORE_W, C.STORE_H), Image.LANCZOS).save(dst, quality=92)
    return dict(file=str(Path(dst).relative_to(C.RUN)), raw_sha256=raw, sha256=hashlib.sha256(Path(dst).read_bytes()).hexdigest())


def main():
    w = C.windows(set(C.DEV + C.CONF))
    need = sorted({(x['session'], x['s0'] + k) for x in w.values() for k in range(x['N'])})
    man = C.RUN / 'frames_manifest.jsonl'
    done = {r['file'] for r in C.readrows(man)} if man.exists() else set()
    todo = [(s, f) for s, f in need if f'frames/{s}/{f}.jpg' not in done]
    print('frames', len(need), 'todo', len(todo), flush=True)
    with man.open('a') as out, Pool(6) as pool:
        for i in range(0, len(todo), 120):
            part = todo[i:i + 120]
            tmp = Path(tempfile.mkdtemp(prefix='raw_', dir=C.RUN))
            by = {}
            for s, f in part:
                by.setdefault(s, []).append(f)
            for s, fs in by.items():
                (C.RUN / 'frames' / s).mkdir(parents=True, exist_ok=True)
                subprocess.run(['gcloud', 'storage', 'cp', '-q', '--project', 'accountable-sterile-field'] +
                               [f'{BUCKET}/{s}/{s}_axis4_{f:06d}.jpg' for f in fs] + [str(tmp) + '/'], check=True)
            jobs = [(str(tmp / f'{s}_axis4_{f:06d}.jpg'), str(C.RUN / 'frames' / s / f'{f}.jpg')) for s, f in part]
            for r in pool.map(resize, jobs):
                out.write(json.dumps(r) + '\n')
            out.flush()
            shutil.rmtree(tmp, ignore_errors=True)
            print(f'{min(i + 120, len(todo))}/{len(todo)}', flush=True)


if __name__ == '__main__':
    main()
