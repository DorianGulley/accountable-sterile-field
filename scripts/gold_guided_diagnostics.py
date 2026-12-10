"""Stage 1 gold-guided extraction diagnostics (offline; the only reader of gold).

Every extraction arm is turned into the same physical *fact table* and then read
by one frozen interpreter: the run-006 class conditions (multiclass_rules
.zone_classes for A/B/C zone facts, and the flat D condition near∧front∧passing
for pair facts). Gold class/interval labels are aligned to those facts only
afterwards. Results are gold-guided *event-evidence* diagnostics, not
independently measured physical-predicate accuracy.

Arms
  baseline          frozen run-006 Qwen observations, flat edges (unchanged)
  <name>            baseline edges with selected predicates replaced by an
                    actual extractor's evidence file (one change at a time)

Hypothetical oracle substitutions are computed separately (section
`oracle_bottlenecks`) and never enter an arm's facts or gate metrics.
"""
import argparse
import collections
import copy
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'notebooks/qwen_benchmark_runs'
PHYSICAL = RUNS / 'multiclass-physical-subset-006'
sys.path.insert(0, str(PHYSICAL))
import physical_multiclass_rules as R  # noqa: E402  frozen run-local copy
import multiclass_rules as BASE  # noqa: E402

DEV_QIDS = ['q0623', 'q0295', 'q0411', 'q0332', 'q1433', 'q0619', 'q0334', 'q0137', 'q1066', 'q1767']
EXT_QIDS = ['q0501', 'q0042']  # run-006 development D diagnostics (extension check, amendment 3)
TOLERANCE_S = 0.2  # one 5-fps sample either side of an annotated interval
COMPONENTS = {
    'A': [('sterile', 'T'), ('near', 'T'), ('back', 'T')],
    'B': [('sterile', 'T'), ('outside', 'T'), ('near', 'T'), ('contact', 'F'), ('handling', 'F')],
    'C': [('sterile', 'T'), ('outside', 'T'), ('clothing', 'scrub_uniform'), ('contact|handling', 'T')],
    'D': [('near', 'T'), ('front', 'T'), ('passing', 'T')],
}


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def fsha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def readrows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


# ---------------------------------------------------------------- fact tables
def baseline_facts(threshold=.15, policy='relaxed', qids=None):
    """Frozen run-006 graph edges (flat arm input), exactly as the old readout saw them."""
    inputs = json.loads((PHYSICAL / 'multiclass_inputs.json').read_text())['jobs']
    rows = readrows(PHYSICAL / 'results/multiclass_evidence.jsonl')
    manifests = {m['qid']: m for m in json.loads((PHYSICAL / 'focused_manifest.json').read_text())}
    facts = []
    for q in qids or DEV_QIDS:
        if q not in manifests:
            continue
        m = manifests[q]
        g = R.build_graph(m, [x for x in inputs if x['qid'] == q], [x for x in rows if x['qid'] == q], threshold, policy)
        for f in g['zone_edges']:
            facts.append(dict(kind='zone', qid=q, **{k: f[k] for k in ['person', 'target', 'n', 't', 'sterile', 'near', 'gap_ratio',
                                                                         'back', 'contact', 'handling', 'object_belongs', 'clothing', 'outside', 'id']}))
        for f in g['pair_edges']:
            facts.append(dict(kind='pair', qid=q, **{k: f[k] for k in ['person', 'target', 'n', 't', 'near', 'front', 'passing', 'motion', 'id']}))
    return facts


def substitute(facts, evidence, predicates):
    """Replace only `predicates` with an actual extractor's values keyed by (kind,qid,person,target,n).

    Facts the extractor did not cover keep U for the substituted predicate (never
    the baseline value), so coverage loss is visible rather than hidden."""
    table = {(e['kind'], e['qid'], e['person'], e['target'], e['n']): e for e in evidence}
    out = []
    for f in facts:
        g = copy.deepcopy(f)
        e = table.get((f['kind'], f['qid'], f['person'], f['target'], f['n']))
        for spec in predicates.get(f['kind'], []):
            p, _, src = spec.partition('<')  # 'front<front_smoothed' reads another evidence field
            src = src or p
            g[p] = e[src] if e and src in e else 'U'
        g['substituted'] = sorted(predicates.get(f['kind'], []))
        out.append(g)
    return out


# ---------------------------------------------------------------- interpreter (frozen)
def classes_of(f):
    if f['kind'] == 'zone':
        return BASE.zone_classes(f)
    return ['D'] if (f['near'] == 'T' and f['front'] == 'T' and f['passing'] == 'T') else []


def component_status(f, cls):
    out = {}
    for name, want in COMPONENTS[cls]:
        if name == 'contact|handling':
            vals = [f.get('contact', 'U'), 'T' if (f.get('handling') == 'T' and f.get('object_belongs') == 'T') else
                    'F' if f.get('handling') == 'F' else 'U']
            v = 'T' if 'T' in vals else 'F' if vals == ['F', 'F'] else 'U'
        else:
            v = f.get(name, 'U')
        if name == 'clothing':
            out[name] = 'S' if v == want else 'U' if v in ('unclear', 'U', None) else 'N'
        else:
            out[name] = 'S' if v == want else 'U' if v in ('U', None) else 'N'
    return out


def kind_for(cls):
    return 'pair' if cls == 'D' else 'zone'


# ---------------------------------------------------------------- gold alignment
def load_gold():
    windows = pickle.load(open(PHYSICAL / 'kit/data/inputs_full_min0.4.pkl', 'rb'))
    intervals = json.loads((PHYSICAL / 'kit/data/gold_intervals_full.json').read_text())
    return windows, intervals


def diagnose(facts, qids, windows, intervals, label):
    by_person = collections.defaultdict(list)
    for f in facts:
        by_person[f['qid'], f['person']].append(f)
    as_other = collections.defaultdict(list)
    for f in facts:
        if f['kind'] == 'pair':
            as_other[f['qid'], f['target']].append(f)
    positives, controls = [], []
    for q in qids:
        w = windows[q]
        mixed = any(c != 'E' for c in w['gold'].values())
        for p in w['ids']:
            gold = w['gold'][p]
            mine = by_person[q, p]
            chains = collections.defaultdict(list)
            for f in mine:
                for c in classes_of(f):
                    chains[c].append(f)
            if gold == 'E':
                controls.append(dict(qid=q, person=p, mixed_clip=mixed, facts=len(mine),
                                     chain_classes=sorted(chains), chain_ids={c: [f['id'] for f in v][:4] for c, v in chains.items()}))
                continue
            spans = intervals.get(q, {}).get(p, [])
            inside = lambda f: any(s - TOLERANCE_S <= f['t'] <= e + TOLERANCE_S for s, e in spans)
            cand = [f for f in mine if f['kind'] == kind_for(gold) and inside(f)]
            compatible = [f for f in chains.get(gold, []) if inside(f)]
            row = dict(qid=q, person=p, gold=gold, intervals=spans, facts=len(mine), in_interval_facts=len(cand),
                       compatible=bool(compatible), compatible_ids=[f['id'] for f in compatible][:6],
                       compatible_times=sorted({f['t'] for f in compatible}),
                       other_chain_classes=sorted(c for c in chains if c != gold),
                       chain_outside_interval=bool(chains.get(gold)) and not compatible)
            if not compatible:
                if not cand:
                    row['failure'] = 'no_fact_in_interval'
                else:
                    stats = [component_status(f, gold) for f in cand]
                    best = max(range(len(cand)), key=lambda i: sum(v == 'S' for v in stats[i].values()))
                    row['failure'] = 'incomplete_chain'
                    row['best_fact'] = dict(id=cand[best]['id'], t=cand[best]['t'], components=stats[best])
                    row['component_counts'] = {k: dict(collections.Counter(s[k] for s in stats)) for k in stats[0]}
                    # Oracle: which single component, if supplied as satisfied, completes a chain somewhere in-interval.
                    singles = collections.defaultdict(lambda: collections.Counter())
                    for s in stats:
                        missing = [k for k, v in s.items() if v != 'S']
                        if len(missing) == 1:
                            singles[missing[0]][s[missing[0]]] += 1
                    row['oracle_single_substitutions'] = {k: dict(v) for k, v in singles.items()}
                    row['oracle_ambiguous'] = len(singles) > 1
                if gold == 'D':
                    rev = [f for f in as_other[q, p] if classes_of(f) == ['D'] and inside(f)]
                    row['reversed_role_chain'] = bool(rev)
            positives.append(row)
    # predicate distributions
    dist = collections.defaultdict(collections.Counter)
    for f in facts:
        for k in (['near', 'back', 'contact', 'handling'] if f['kind'] == 'zone' else ['near', 'front', 'passing']):  # noqa
            dist[f"{f['kind']}.{k}"][f[k]] += 1
    e_people = len(controls)
    unsupported = [c for c in controls if c['chain_classes']]
    by_class = {k: sum(k in c['chain_classes'] for c in controls) for k in 'ABCD'}
    pos_by = {k: dict(support=sum(r['gold'] == k for r in positives), compatible=sum(r['gold'] == k and r['compatible'] for r in positives))
              for k in 'ABCD'}
    return dict(arm=label, qids=qids, facts=len(facts), facts_sha256=sha(sorted(facts, key=lambda f: (f['qid'], f['id'], f['n']))),
                positives=positives, controls=controls,
                summary=dict(
                    positive_coverage=pos_by,
                    ABD_compatible=sum(pos_by[k]['compatible'] for k in 'ABD'),
                    ABD_support=sum(pos_by[k]['support'] for k in 'ABD'),
                    C_compatible=pos_by['C']['compatible'],
                    E_people=e_people, E_people_with_unsupported_chain=len(unsupported),
                    E_unsupported_by_class=by_class,
                    E_unsupported_mixed_clips=sum(1 for c in unsupported if c['mixed_clip']),
                    E_unsupported_E_only_clips=sum(1 for c in unsupported if not c['mixed_clip']),
                    positives_with_other_class_chain=sum(bool(r['other_chain_classes']) for r in positives),
                    predicate_distribution={k: dict(v) for k, v in sorted(dist.items())}))


def render(report):
    s = report['summary']
    lines = [f"### {report['arm']}", '',
             f"facts={report['facts']} · A/B/D gold-compatible {s['ABD_compatible']}/{s['ABD_support']} · C {s['C_compatible']}/{s['positive_coverage']['C']['support']} · "
             f"E people with unsupported complete chain {s['E_people_with_unsupported_chain']}/{s['E_people']} (by class {s['E_unsupported_by_class']}; "
             f"mixed {s['E_unsupported_mixed_clips']}, E-only {s['E_unsupported_E_only_clips']})", '',
             '| qid | person | gold | facts in interval | compatible | failure | best components | oracle single fixes |', '|---|---|---|---:|---|---|---|---|']
    for r in report['positives']:
        lines.append(f"| {r['qid']} | {r['person']} | {r['gold']} | {r['in_interval_facts']} | {'yes' if r['compatible'] else 'no'} | {r.get('failure', '')}"
                     f"{' (reversed-role D chain)' if r.get('reversed_role_chain') else ''} | {r.get('best_fact', {}).get('components', '')} | {r.get('oracle_single_substitutions', '')} |")
    lines += ['', 'Predicate distribution: ' + json.dumps(s['predicate_distribution'])]
    return '\n'.join(lines)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    a.add_argument('--arm', action='append', default=[], help='name=evidence.jsonl:kind.pred,kind.pred')
    a.add_argument('--qids', default='paired', choices=['paired', 'all', 'extension', 'pooled'])
    a.add_argument('--threshold', type=float, default=.15)
    a.add_argument('--out', default='diagnostics')
    args = a.parse_args()
    windows, intervals = load_gold()
    manifests = {m['qid'] for m in json.loads((PHYSICAL / 'focused_manifest.json').read_text())}
    qids = {'paired': [q for q in DEV_QIDS if q in manifests], 'all': DEV_QIDS, 'extension': EXT_QIDS, 'pooled': [q for q in DEV_QIDS if q in manifests] + EXT_QIDS}[args.qids]
    base = baseline_facts(args.threshold, 'relaxed', qids)
    reports = [diagnose(base, qids, windows, intervals, 'baseline')]
    for spec in args.arm:
        name, rest = spec.split('=', 1)
        rest, _, add = rest.partition('|add=')  # optional extra fact file appended to the arm
        path, preds = rest.split(':')
        want = collections.defaultdict(list)
        for kp in filter(None, preds.split(',')):
            k, p = kp.split('.', 1)
            want[k].append(p)
        facts = substitute(base, readrows(args.run / path), want) if want else list(base)
        extra = [f for f in readrows(args.run / add) if f['qid'] in qids] if add else []
        reports.append(diagnose(facts + extra, qids, windows, intervals, name))
        reports[-1]['evidence'] = dict(file=path, sha256=fsha(args.run / path), substituted=dict(want),
                                       added=dict(file=add, sha256=fsha(args.run / add), facts=len(extra)) if add else None)
    out = args.run / args.out
    out.mkdir(exist_ok=True)
    (out / 'report.json').write_text(json.dumps(dict(threshold=args.threshold, qids=qids, tolerance_s=TOLERANCE_S,
                                                     interpreter='run-006 multiclass_rules.zone_classes + flat D', reports=reports), indent=1) + '\n')
    (out / 'report.md').write_text('\n\n'.join(render(r) for r in reports) + '\n')
    print('\n\n'.join(render(r) for r in reports))
