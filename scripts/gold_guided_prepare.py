"""Stage 1 (gold-guided extraction diagnostics): prepare gold-free extractor inputs.

Writes RUN/tracks.json containing, for each development clip only, the local
frame files, the supplied tracked person boxes and the supplied zone context.
Gold classes and breach intervals are deliberately stripped so any extractor
that reads this file cannot see them. Gold is read only by
gold_guided_diagnostics.py, offline, after extraction.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / 'notebooks/physical_evidence_benchmark'
PHYSICAL = ROOT / 'notebooks/qwen_benchmark_runs/multiclass-physical-subset-006'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(run, split='development'):
    import pickle
    project = json.loads((LABELS / 'project.json').read_text())
    windows = pickle.load(open(PHYSICAL / 'kit/data/inputs_full_min0.4.pkl', 'rb'))
    clips = []
    for c in project['clips']:
        if c['split'] != split:
            continue
        w = windows[c['qid']]
        people = []
        for p in c['people']:
            people.append(dict(id=p['id'], boxes=p['boxes'],
                               zone_by_n={str(int(f) - w['s0']): z for f, z in w['zfr'][p['id']].items()}))
        clips.append(dict(qid=c['qid'], session=c['session'], W=c['duration_s'], fps=c['fps'], s0=w['s0'],
                          source_size=c['source_size'],
                          frames=[dict(n=i, file=str((LABELS / 'frames' / f).relative_to(ROOT)),
                                       sha256=project['provenance']['source_sha256'][f])
                                  for i, f in enumerate(c['frame_names'])],
                          context={pid: line for pid, line in w['c3'].items()}, phase=w['phase'], people=people))
    text = json.dumps(dict(split=split, labels_stripped=True, clips=clips), indent=1)
    for forbidden in ('gold', 'intervals', 'category'):
        assert f'"{forbidden}' not in text, forbidden
    run.mkdir(parents=True, exist_ok=True)
    (run / 'tracks.json').write_text(text + '\n')
    for c in clips:
        for f in c['frames']:
            assert sha(ROOT / f['file']) == f['sha256'], f['file']
    print('Prepared', len(clips), split, 'clips;', sum(len(c['people']) for c in clips), 'people; sha256', sha(run / 'tracks.json'))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    prepare(a.parse_args().run.resolve())
