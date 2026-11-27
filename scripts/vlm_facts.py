"""Convert vlm_resolution_probe responses into evidence facts, one file per resolution.

zone: back (orientation=="back" -> T; front/side -> F; unclear -> U), near (within_one_foot),
      contact (contact)
pair: front for subject=red/blue from the directed answers, near (within_one_foot)
Unparseable responses become U. Keys match the baseline fact keys.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_resolution_probe import parse  # noqa: E402

YN = {'yes': 'T', 'no': 'F'}


def main(run):
    rows = [json.loads(s) for s in (run / 'vlm/responses.jsonl').read_text().splitlines() if s.strip()]
    stats = collections.defaultdict(collections.Counter)
    for res in ('low', 'high'):
        out = []
        for r in rows:
            if r['resolution'] != res:
                continue
            o = parse(r['text']) or {}
            stats[res]['parsed' if o else 'unparsed'] += 1
            kind, q, a, b, n = r['key'].split('|')
            n = int(n)
            if kind == 'zone':
                ori = str(o.get('orientation', '')).lower()
                out.append(dict(kind='zone', qid=q, person=a, target=b, n=n,
                                back='T' if ori == 'back' else 'F' if ori in ('front', 'side') else 'U',
                                near=YN.get(str(o.get('within_one_foot', '')).lower(), 'U'),
                                contact=YN.get(str(o.get('contact', '')).lower(), 'U')))
            else:
                near = YN.get(str(o.get('within_one_foot', '')).lower(), 'U')
                out.append(dict(kind='pair', qid=q, person=a, target=b, n=n, near=near,
                                front=YN.get(str(o.get('red_front_to_blue_back', '')).lower(), 'U')))
                out.append(dict(kind='pair', qid=q, person=b, target=a, n=n, near=near,
                                front=YN.get(str(o.get('blue_front_to_red_back', '')).lower(), 'U')))
        path = run / f'vlm/facts_{res}.jsonl'
        path.write_text(''.join(json.dumps(x) + '\n' for x in out))
        for x in out:
            for k in ('back', 'near', 'contact', 'front'):
                if k in x:
                    stats[f'{res}.{x["kind"]}.{k}'][x[k]] += 1
    # agreement between resolutions on identical keys
    lo = {(x['kind'], x['qid'], x['person'], x['target'], x['n']): x for x in map(json.loads, (run / 'vlm/facts_low.jsonl').read_text().splitlines())}
    hi = {(x['kind'], x['qid'], x['person'], x['target'], x['n']): x for x in map(json.loads, (run / 'vlm/facts_high.jsonl').read_text().splitlines())}
    agree = collections.defaultdict(collections.Counter)
    for k in lo.keys() & hi.keys():
        for p in ('back', 'near', 'contact', 'front'):
            if p in lo[k]:
                agree[f'{k[0]}.{p}']['same' if lo[k][p] == hi[k][p] else 'diff'] += 1
    report = dict(stats={k: dict(v) for k, v in stats.items()}, low_vs_high_agreement={k: dict(v) for k, v in agree.items()})
    (run / 'vlm/facts_summary.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    main(a.parse_args().run.resolve())
