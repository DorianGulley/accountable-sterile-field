"""Rebuild the clean 512x288 frames for v2 TRAINING sessions (deleted after detection), one session at a time.

Same chain as leakfree_stream_detect.py used for the test sessions: 4K -> 1280x720 LANCZOS -> JPEG q92 -> reload ->
512x288 LANCZOS -> JPEG q95. Integrity: the raw 4K file and the 1280 q92 intermediate must match the SHA256 values
recorded in RUN/frames_manifest.jsonl during detection, so the frames are bit-identical to what detection saw.
Then builds that session's C4 package (leakfree_build_c4.py --pkg pkg_t2 --sessions S), and with --upload streams it
to the VM and deletes the local frames (the laptop disk is nearly full).
Usage: LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_stream_frames.py [--sessions S011 ...] [--upload]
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
PKG = 'pkg_t2'


def frames_for(s, need, man):
    d512 = C.RUN / 'frames512' / s
    d512.mkdir(parents=True, exist_ok=True)
    todo = [f for f in need if not (d512 / f'{f}.jpg').exists()]
    for i in range(0, len(todo), CHUNK):
        part = todo[i:i + CHUNK]
        tmp = Path(tempfile.mkdtemp(prefix='sf_', dir=C.RUN))
        try:
            for attempt in range(3):
                r = subprocess.run(['gcloud', 'storage', 'cp', '-q', '--project', 'accountable-sterile-field'] +
                                   [f'{F.BUCKET}/{s}/{s}_axis4_{f:06d}.jpg' for f in part] + [str(tmp) + '/'])
                if r.returncode == 0:
                    break
            else:
                raise RuntimeError(f'download failed for {s}')
            for f in part:
                src, small = tmp / f'{s}_axis4_{f:06d}.jpg', tmp / f'{s}_{f}.jpg'
                m = man[f'frames/{s}/{f}.jpg']
                assert hashlib.sha256(src.read_bytes()).hexdigest() == m['raw_sha256'], f'raw hash differs {s} {f}'
                Image.open(src).convert('RGB').resize((C.STORE_W, C.STORE_H), Image.LANCZOS).save(small, quality=92)
                assert hashlib.sha256(small.read_bytes()).hexdigest() == m['sha256'], f'1280 intermediate differs {s} {f}'
                Image.open(small).convert('RGB').resize((512, 288), Image.LANCZOS).save(d512 / f'{f}.jpg', quality=95)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return d512


def main(sessions, upload):
    need_all = json.loads((C.RUN / 'v2_frames_needed.json').read_text())
    man = {r['file']: r for r in C.readrows(C.RUN / 'frames_manifest.jsonl')}
    done_p = C.RUN / PKG / 'sessions_done.txt'
    (C.RUN / PKG).mkdir(exist_ok=True)
    done = set(done_p.read_text().split()) if done_p.exists() else set()
    for s in sessions:
        if s in done:
            continue
        need = sorted(f for ss, f in need_all if ss == s)
        d512 = frames_for(s, need, man)
        print(s, 'frames', len(need), 'verified', flush=True)
        subprocess.run([sys.executable, str(Path(__file__).parent / 'leakfree_build_c4.py'), '--pkg', PKG, '--sessions', s], check=True)
        if upload:
            subprocess.run(['bash', str(Path(__file__).parent / 'leakfree_cloud_lp.sh'), 'upload-session', s], check=True)
            for q in [r['qid'] for r in C.readrows(C.RUN / PKG / f'requests_{s}.jsonl')]:
                shutil.rmtree(C.RUN / PKG / 'frames' / q, ignore_errors=True)
            shutil.rmtree(d512, ignore_errors=True)
        with done_p.open('a') as fh:
            fh.write(s + '\n')
        print(s, 'done', flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--sessions', nargs='*', default=None)
    a.add_argument('--upload', action='store_true')
    x = a.parse_args()
    assert C.VERSION == 'v2'
    main(x.sessions or C.NEW_TRAIN, x.upload)
