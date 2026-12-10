"""Prepare 20 local, source-frame videos for human physical-evidence labeling."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'notebooks/physical_evidence_benchmark'
KIT = ROOT / 'notebooks/qwen_benchmark_runs/multiclass-physical-subset-006/kit/data'
SESSIONS = {'development': {'S041', 'S037', 'S017', 'S035', 'S060'},
            'confirmation': {'S040', 'S034', 'S066', 'S061', 'S056'}}
PILOT = [('q0623', 'A'), ('q0295', 'B'), ('q0411', 'C'), ('q0332', 'D'), ('q1433', 'E')]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose(windows, baseline):
    selected = []
    def valid(q, split):
        v = windows[q]
        return (v['session'] in SESSIONS[split] and v['W'] == 3 and not v['flags']
                and 2 <= len(v['ids']) <= 10 and not any(
                    windows[s['qid']]['session'] == v['session'] and
                    max(windows[s['qid']]['s0'], v['s0']) <
                    min(windows[s['qid']]['s0'] + windows[s['qid']]['N'], v['s0'] + v['N'])
                    for s in selected))
    def add(q, category, split, pilot=False, sampling='class-stratified'):
        assert valid(q, split), q
        labels = set(windows[q]['gold'].values())
        assert labels == {'E'} if category == 'E' else category in labels
        selected.append(dict(qid=q, category=category, split=split, pilot=pilot, sampling=sampling))
    for q, category in PILOT:
        add(q, category, 'development', True, 'pilot; all-E random' if category == 'E' else 'pilot')
    add('q0334', 'D', 'development')
    add('q1767', 'E', 'development', sampling='all-E hard negative')
    for q, c in [('q0023', 'A'), ('q0308', 'B'), ('q0706', 'C'), ('q0327', 'D')]:
        add(q, c, 'confirmation')
    add('q2180', 'E', 'confirmation', sampling='all-E hard negative')
    add('q1630', 'E', 'confirmation', sampling='all-E random')
    quotas = {'development': dict(A=2, B=1, C=1, D=2, E=4),
              'confirmation': dict(A=1, B=2, C=2, D=1, E=4)}
    for split, counts in quotas.items():
        for c, count in counts.items():
            while sum(s['split'] == split and s['category'] == c for s in selected) < count:
                candidates = [q for q, v in windows.items() if valid(q, split) and
                              (set(v['gold'].values()) == {'E'} if c == 'E' else c in v['gold'].values())]
                hard = c == 'E' and sum(s['split'] == split and 'hard' in s['sampling'] for s in selected) < 2
                if hard:
                    candidates = [q for q in candidates if any(x['class'] != 'E' for x in baseline.get(q, {}).values())]
                assert candidates, (split, c)
                q = min(candidates, key=lambda q: hashlib.sha256(('2026|' + q).encode()).hexdigest())
                add(q, c, split, sampling=('all-E hard negative' if hard else 'all-E random') if c == 'E' else 'class-stratified')
    assert len(selected) == 20
    return sorted(selected, key=lambda s: (not s['pilot'], s['split'] == 'confirmation', s['category'], s['qid']))


def prepare(out):
    import imageio_ffmpeg
    out.mkdir(parents=True, exist_ok=True)
    windows = pickle.load(open(KIT / 'inputs_full_min0.4.pkl', 'rb'))
    intervals = json.loads((KIT / 'gold_intervals_full.json').read_text())
    baseline_path = ROOT / 'notebooks/qwen_benchmark_runs/temporal-actor-contact-full-001/baseline_c4.jsonl'
    baseline = {r['qid']: json.loads(r['text']) for r in map(json.loads, baseline_path.read_text().splitlines()) if r['cond'] == 'C4'}
    selection = choose(windows, baseline)
    selection_path = out / 'selection.json'
    if selection_path.exists():
        assert json.loads(selection_path.read_text()) == selection, 'Existing selection changed; use a new project directory'
    selection_path.write_text(json.dumps(selection, indent=2) + '\n')
    print('Selected 20 clips: 10 development, 10 confirmation; 8 entirely E.', flush=True)
    # Reuse cached source frames. Never substitute rendered/marked model input images.
    cache = {}
    for p in (ROOT / 'notebooks/qwen_benchmark_runs').rglob('S*_axis4_*.jpg'):
        cache.setdefault(p.name, p)
    jobs = []
    for s in selection:
        v = windows[s['qid']]
        for n in range(v['N']):
            name = f"{v['session']}_axis4_{v['s0']+n:06d}.jpg"
            jobs.append((name, v['session']))
    frames = out / 'frames'; frames.mkdir(exist_ok=True)
    def fetch(item):
        name, session = item; dst = frames / name
        if not dst.exists():
            if name in cache:
                shutil.copy2(cache[name], dst)
            else:
                tmp = dst.with_suffix('.part')
                subprocess.run(['gcloud', 'storage', 'cp', f'gs://bucket-surgery-students-qwen/frames/{session}/{name}', str(tmp), '--quiet'],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               env=dict(os.environ, CLOUDSDK_PYTHON=sys.executable))
                tmp.replace(dst)
        from PIL import Image
        with Image.open(dst) as image:
            assert image.size == (3840, 2160)
            image.verify()
        return name, digest(dst)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        checksums = dict(pool.map(fetch, jobs))
    print('Verified', len(checksums), 'original 4K source frames.', flush=True)
    old = json.loads((ROOT / 'notebooks/qwen_benchmark_runs/multiclass-physical-subset-006/focused_manifest.json').read_text())
    proposals = {m['qid']: m.get('workspace_nodes', []) for m in old if m['cohort'] != 'confirmation'}
    media = out / 'media'; media.mkdir(exist_ok=True)
    clips = []
    for i, s in enumerate(selection):
        q = s['qid']; v = windows[q]; video = media / (q + '.mp4')
        if not video.exists():
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
                            '-framerate', '5', '-start_number', str(v['s0']), '-i', str(frames / f"{v['session']}_axis4_%06d.jpg"),
                            '-frames:v', str(v['N']), '-vf', 'scale=1920:1080', '-c:v', 'libx264', '-crf', '18',
                            '-preset', 'fast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)], check=True)
        people = []
        for person in v['ids']:
            b = v['boxes'][v['boxes'].P == person]
            people.append(dict(id=person, gold_class=v['gold'][person], intervals=intervals[q].get(person, []),
                               boxes=[dict(n=int(row.frame_index-v['s0']), box=[float(row.x1), float(row.y1), float(row.x2), float(row.y2)])
                                      for row in b.itertuples() if 0 <= row.frame_index-v['s0'] < v['N']]))
        surfaces = [dict(id=n['id'], kind='operative_site' if n['kind'] == 'operative patient site' else 'instrument_surface',
                         box=[round(x/d, 3) for x, d in zip(n['box'], [3.84, 2.16, 3.84, 2.16])], status='unreviewed',
                         source='model proposal; not a human label', start_s=0, end_s=3)
                    for n in proposals.get(q, [])]
        clips.append(dict(**s, number=i+1, session=v['session'], duration_s=v['W'], fps=5, source_size=[3840, 2160],
                          frame_names=[f"{v['session']}_axis4_{v['s0']+n:06d}.jpg" for n in range(v['N'])],
                          video=f'/media/{q}.mp4', people=people, proposals=surfaces))
        print(f'Prepared {i+1}/20 {q}', flush=True)
    project = dict(schema_version=1, id='physical-evidence-2026-001', title='Physical evidence benchmark',
                   description='20 three-second clips · 8 entirely E · five-clip pilot', clips=clips,
                   annotation_policy='Human physical observations; gold classes/times visible for reference. Model proposals are never accepted automatically. Unanswered facts are unlabeled, not negative. Confirmation sessions are disjoint; human annotations must not be used for development tuning.',
                   provenance=dict(source_frames='gs://bucket-surgery-students-qwen/frames/', source_fps=5,
                                   playback='Real consecutive source frames at 5 fps; no synthetic interpolation; video encoded at 1080p; full 4K frames available when paused.',
                                   gold_sha256=digest(KIT/'gold_intervals_full.json'), windows_sha256=digest(KIT/'inputs_full_min0.4.pkl'),
                                   source_sha256=checksums, video_sha256={c['qid']: digest(media/(c['qid']+'.mp4')) for c in clips},
                                   prep_sha256=digest(Path(__file__))))
    (out/'project.json').write_text(json.dumps(project, indent=2)+'\n')
    print('Ready:', out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, default=DEFAULT)
    prepare(p.parse_args().out.resolve())
