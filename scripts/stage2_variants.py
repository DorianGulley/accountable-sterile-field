"""Step 2: precision gating variants of M1+X1, scored per person through the real pipeline.

Development only (9 clips). Variants change only how facts become flips:
  margin   back=T only if facing dot <= M (X1 default -0.5)
  agree    near / back must agree between Qwen and the geometric extractor (any F -> F, else both T -> T, else U)
  persist  a person flips only if >= K distinct frames support the single proposed class
Gold is read only by stage2_pipeline.score_records.
"""
import copy
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import stage2_pipeline as S  # noqa: E402

RUN = ROOT / 'notebooks/qwen_benchmark_runs/gold-guided-extraction-001'
QIDS = ['q0623', 'q0295', 'q0411', 'q0332', 'q1767', 'q1433', 'q0501', 'q0334', 'q0042']
K = lambda e: (e['kind'], e['qid'], e['person'], e['target'], e['n'])  # noqa: E731


def agree(a, b):
    if 'F' in (a, b):
        return 'F'
    return 'T' if a == b == 'T' else 'U'


def table_for(m1x1, x1, margin, mode):
    out = {}
    for k, e in m1x1.items():
        e = dict(e)
        if k[0] == 'zone':
            d = x1[k].get('back_dot')
            e['back'] = 'U' if d is None else 'T' if d <= margin else 'F' if d >= 0 else 'U'
        out[k] = e
    return out


def run(src, base, table, mode, persist, readout='flat'):
    recs = []
    for q in QIDS:
        m = src.manifests[q]
        g0 = src.graph(q)
        g = S.substituted_graph(copy.deepcopy(g0), q, table)
        if mode == 'agree':
            q0 = {(f['person'], f['target'], f['n']): f for f in g0['zone_edges']}
            for f in g['zone_edges']:
                o = q0[f['person'], f['target'], f['n']]
                f['near'], f['back'] = agree(f['near'], o['near']), agree(f['back'], o['back'])
        ev = S.R.candidates(m, g, readout, 1)
        keep = []
        for p in m['ids']:
            mine = [x for x in ev if x['person'] == p]
            cls = {x['class'] for x in mine}
            if len(cls) == 1 and len({x['start_s'] for x in mine}) >= persist:
                keep += mine
        pred, _ = S.R.resolve(m, keep, json.loads(base[q]['text']))
        recs.append(dict(qid=q, cond='C4', W=m['W'], text=json.dumps(pred)))
    return S.score_records(recs, QIDS)


def main():
    src = S.Source(S.PHYSICAL)
    _, starting = S.protocol_predictions()
    m1x1 = {K(e): e for e in S.readrows(RUN / 'stage2/m1x1_facts_dev.jsonl')}
    x1 = {K(e): e for e in S.readrows(RUN / 'pose/facts.jsonl')}
    base = S.score_records(S.run_arm(src, QIDS, starting, 'none')[0], QIDS)
    rows = []
    for margin, mode, persist in itertools.product([-0.5, -0.7, -0.9], ['subst', 'agree'], [1, 2, 3]):
        r = run(src, starting, table_for(m1x1, x1, margin, mode), mode, persist)
        c = S.compare(base, r)
        rows.append(dict(margin=margin, mode=mode, persist=persist, right=c['recoveries'], wrong=c['incorrect_corrections'],
                         acc=round(r['summary']['accuracy'], 3), f1={k: r['classes'][k]['f1'] for k in 'ABCDE'},
                         changes=c['changes']))
        print(f"margin {margin:<5} {mode:<6} persist {persist}  right {c['recoveries']} wrong {c['incorrect_corrections']}  "
              f"acc {r['summary']['accuracy']:.3f}  A {r['classes']['A']['f1']}  B {r['classes']['B']['f1']}")
    print('baseline C4+C acc', round(base['summary']['accuracy'], 3))
    (RUN / 'stage2/variants_dev.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
