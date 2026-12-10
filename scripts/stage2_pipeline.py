"""Stage 2: actual small-sample pipeline comparison for the M1+X1 extractor.

Real fixed decision pipeline (run-006 lineage), no gold or oracle input to predictions:
  starting predictions (original C4, or C4 + C supplement)
  -> run-006 graph built from Qwen physical observations of a SOURCE run
  -> [M1+X1 arm only] zone.near <- M1 metric table proximity, zone.back <- X1 pose
     orientation, pair.front <- X1 pose orientation (U where the extractor has no value)
  -> multiclass_rules.candidates (flat primary; graph secondary on identical observations)
  -> multiclass_rules.resolve (conflicts keep the starting prediction)
  -> analyze_baseline.evaluate (frozen run-006 copy).

Subcommands
  facts SRC RUN --tracks T --keypoints K --out F     label-free M1+X1 facts for SRC's graph edges
  score SRC RUN --facts F --cohort NAME --qids ...   per-class report (gold read only here)
"""
import argparse
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'notebooks/qwen_benchmark_runs'
PHYSICAL = RUNS / 'multiclass-physical-subset-006'
sys.path.insert(0, str(PHYSICAL))
sys.path.insert(1, str(ROOT / 'scripts'))
import physical_multiclass_rules as R  # noqa: E402  frozen run-local readout
import analyze_baseline as A  # noqa: E402  frozen run-local scorer (PHYSICAL copy)
import heuristic_calibration as HC  # noqa: E402
import pose_facts as PF  # noqa: E402
import metric_facts as MF  # noqa: E402

THRESHOLD, POLICY = .15, 'relaxed'  # Stage 1 interpreter, unchanged
VP_ROW = 12100.0  # vertical vanishing row frozen from development keypoints (calibration_fit.json)


def readrows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def fsha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Source:
    """A run directory holding Qwen physical observations in the run-006 format."""

    def __init__(self, path):
        self.path = Path(path)
        self.inputs = json.loads((self.path / 'multiclass_inputs.json').read_text())['jobs']
        self.rows = readrows(self.path / 'results/multiclass_evidence.jsonl')
        self.manifests = {m['qid']: m for m in json.loads((self.path / 'focused_manifest.json').read_text())}
        self.nodes = json.loads((self.path / 'workspace_nodes.json').read_text())

    def graph(self, q):
        return R.build_graph(self.manifests[q], [x for x in self.inputs if x['qid'] == q],
                             [x for x in self.rows if x['qid'] == q], THRESHOLD, POLICY)


# ------------------------------------------------------------------ extractor (label-free)
def calibrate(sessions, fit_path=None):
    """Per-session people-as-rulers fit; f from the frozen development vanishing row."""
    fits = HC.fit_sessions(set(sessions))
    for v in fits.values():
        v['f_vp'] = math.sqrt(max(1.0, (HC.CY - v['y0']) * (VP_ROW - HC.CY)))
        cam = HC.Camera(v['a'], v['y0'], v['f_vp'])
        v['camera_height_m'], v['tilt_deg'] = round(cam.hc, 2), round(math.degrees(cam.theta), 1)
    return fits


def facts(src, run, tracks_names, kp_names):
    tracks = {}
    for name in tracks_names:
        tracks.update({c['qid']: c for c in json.loads((run / name).read_text())['clips']})
    kp = {}
    for name in kp_names:
        kp.update({(r['qid'], r['person'], r['n']): r for r in readrows(run / name)})
    qids = [q for q in src.manifests if q in tracks]
    fits = calibrate({tracks[q]['session'] for q in qids})
    cams = {s: HC.Camera(v['a'], v['y0'], v['f_vp']) for s, v in fits.items()}
    boxes = {(q, n['id']): n['box'] for q, v in src.nodes.items() for n in v}
    track_box = {(q, p['id'], b['n']): b['box'] for q, c in tracks.items() for p in c['people'] for b in p['boxes']}

    def floor(q, pid, n):
        b = track_box.get((q, pid, n))
        if b is None or b[3] >= HC.H - 40:
            return None
        return cams[tracks[q]['session']].to_plane((b[0] + b[2]) / 2, b[3], 0.0)

    out = []
    for q in qids:
        g = src.graph(q)
        cam = cams[tracks[q]['session']]
        for f in g['zone_edges']:
            e = dict(kind='zone', qid=q, person=f['person'], target=f['target'], n=f['n'])
            me = floor(q, f['person'], f['n'])
            poly = HC.box_on_plane(cam, boxes[q, f['target']], HC.TABLE_M)
            gap = None if me is None or poly is None else max(0.0, HC.point_polygon_distance(me, poly) - MF.BODY_R)
            e['near'], e['gap_m'] = MF.tri(gap, MF.NEAR_T, MF.NEAR_F), None if gap is None else round(gap, 3)
            r = kp.get((q, f['person'], f['n']))
            fv = PF.facing(r)
            d = PF.toward_box(PF.waist(r), boxes[q, f['target']]) if r else None
            dot = None if fv is None or d is None else fv[0] * d[0] + fv[1] * d[1]
            e['back'] = PF.tri(dot, PF.BACK_T, PF.BACK_F, greater=False)
            out.append(e)
        for f in g['pair_edges']:
            e = dict(kind='pair', qid=q, person=f['person'], target=f['target'], n=f['n'])
            me, other = kp.get((q, f['person'], f['n'])), kp.get((q, f['target'], f['n']))
            fv, fo = PF.facing(me), PF.facing(other)
            d = PF.unit((PF.ground(other['box'])[0] - PF.ground(me['box'])[0],
                         PF.ground(other['box'])[1] - PF.ground(me['box'])[1])) if me and other else None
            if fv is None or fo is None or d is None:
                e['front'] = 'U'
            else:
                a, b = fv[0] * d[0] + fv[1] * d[1], fo[0] * d[0] + fo[1] * d[1]
                e['front'] = 'T' if a >= PF.FRONT_T and b >= PF.FRONT_T else 'F' if a <= PF.FRONT_F or b <= PF.FRONT_F else 'U'
            out.append(e)
    return out, fits


# ------------------------------------------------------------------ pipeline + scoring
SUBST = {'zone': ('near', 'back'), 'pair': ('front',)}


def substituted_graph(g, q, table):
    for kind, key in (('zone', 'zone_edges'), ('pair', 'pair_edges')):
        for f in g[key]:
            e = table.get((kind, q, f['person'], f['target'], f['n']))
            for p in SUBST[kind]:
                f[p] = e[p] if e and p in e else 'U'
    return g


def protocol_predictions():
    p = json.loads((PHYSICAL / 'protocol.json').read_text())
    starting, reference = Path(p['starting_predictions']), Path(p['reference_predictions'])
    assert fsha(starting) == p['starting_predictions_sha256'] and fsha(reference) == p['reference_predictions_sha256']
    load = lambda path: {x['qid']: x for x in readrows(path) if x['cond'] == 'C4'}  # noqa: E731
    return load(reference), load(starting)


def run_arm(src, qids, base, arm, table=None, readout='flat'):
    records, audits = [], []
    for q in qids:
        m = src.manifests[q]
        b = json.loads(base[q]['text'])
        if arm == 'none':
            pred = b
        else:
            g = src.graph(q)
            if arm == 'm1x1':
                g = substituted_graph(g, q, table)
            ev = R.candidates(m, g, readout, 1 if readout == 'flat' else 2)
            pred, audit = R.resolve(m, ev, b)
            audits += [dict(qid=q, **x) for x in audit]
        records.append(dict(qid=q, cond='C4', W=m['W'], text=json.dumps(pred)))
    return records, audits


def score_records(records, qids):
    windows = pickle.load(open(PHYSICAL / 'kit/data/inputs_full_min0.4.pkl', 'rb'))
    intervals = json.loads((PHYSICAL / 'kit/data/gold_intervals_full.json').read_text())
    people, units, failures = A.evaluate(records, {q: windows[q] for q in qids}, intervals, ['C4'])
    s = A.summary(people, units)
    classes = {c: A.class_metrics(people, c) for c in A.CLASSES}
    s['macro_f1_ABCDE'] = sum((classes[c]['f1'] or 0) for c in 'ABCDE') / 5
    s['macro_f1_ABCD'] = sum((classes[c]['f1'] or 0) for c in 'ABCD') / 4
    return dict(summary=s, classes=classes, people=people, failures=failures)


def compare(before, after):
    lookup = {(r['qid'], r['person']): r for r in before['people']}
    ch = [dict(qid=r['qid'], person=r['person'], gold=r['gold'], before=lookup[r['qid'], r['person']]['prediction'],
               after=r['prediction']) for r in after['people'] if r['prediction'] != lookup[r['qid'], r['person']]['prediction']]
    return dict(changes=ch, recoveries=sum(x['after'] == x['gold'] for x in ch),
                incorrect_corrections=sum(x['after'] != x['gold'] for x in ch),
                regressions=sum(x['before'] == x['gold'] for x in ch),
                new_false_alarms=sum(x['gold'] == 'E' and x['after'] != 'E' for x in ch),
                wrong_breach_class=sum(x['gold'] != 'E' and x['after'] not in (x['gold'], 'E') for x in ch),
                recovered_classes=sorted({x['gold'] for x in ch if x['after'] == x['gold']}))


def gate(new, base):
    f1 = lambda r, c: r['classes'][c]['f1'] or 0  # noqa: E731
    comp = compare(base, new)
    return dict(ABD_some_improved=any(f1(new, c) > f1(base, c) for c in 'ABD'),
                ABD_none_declined=all(f1(new, c) >= f1(base, c) for c in 'ABD'),
                C_not_declined=f1(new, 'C') >= f1(base, 'C'),
                precision_guard=comp['incorrect_corrections'] <= comp['recoveries'])


def score(src, qids, table, cohort):
    reference, starting = protocol_predictions()
    arms = {}
    arms['original_C4'] = score_records(run_arm(src, qids, reference, 'none')[0], qids)
    arms['C4+C_supplement'] = score_records(run_arm(src, qids, starting, 'none')[0], qids)
    for readout in ('flat', 'graph'):
        for name, arm in (('qwen_run006', 'qwen'), ('M1+X1', 'm1x1')):
            recs, audit = run_arm(src, qids, starting, arm, table, readout)
            r = score_records(recs, qids)
            r['audit'] = audit
            r['vs_C4+C_supplement'] = compare(arms['C4+C_supplement'], r)
            r['vs_original_C4'] = compare(arms['original_C4'], r)
            arms[f'{name}_{readout}'] = r
    new = arms['M1+X1_flat']
    gates = {ref: gate(new, arms[ref]) for ref in ('C4+C_supplement', 'original_C4', 'qwen_run006_flat')}
    for g in gates.values():
        g['passed'] = all(g.values())
    return dict(cohort=cohort, qids=qids, arms=arms, gate2=gates)


def table_md(rep):
    lines = ['| Arm | Acc | A F1 | B F1 | C F1 | D F1 | E F1 | A-D macro F1 | Changes vs C4+C (right/wrong) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    fmt = lambda x: '—' if x is None else f'{x * 100:.1f}'  # noqa: E731
    for name, r in rep['arms'].items():
        c = r.get('vs_C4+C_supplement')
        lines.append('| ' + ' | '.join([name, fmt(r['summary']['accuracy'])] + [fmt(r['classes'][k]['f1']) for k in 'ABCDE'] +
                                       [fmt(r['summary']['macro_f1_ABCD']),
                                        '—' if c is None else f"{c['recoveries']}/{c['incorrect_corrections']}"]) + ' |')
    return '\n'.join(lines)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode', choices=['facts', 'score'])
    a.add_argument('source', type=Path)
    a.add_argument('run', type=Path)
    a.add_argument('--tracks', default='tracks.json,tracks_ext.json')
    a.add_argument('--keypoints', default='pose/keypoints.jsonl,pose_ext/keypoints.jsonl')
    a.add_argument('--facts', default='stage2/m1x1_facts.jsonl')
    a.add_argument('--cohort', default='development')
    a.add_argument('--qids', default='')
    a.add_argument('--out', default='stage2')
    x = a.parse_args()
    src, run = Source(x.source.resolve()), x.run.resolve()
    if x.mode == 'facts':
        out, fits = facts(src, run, x.tracks.split(','), x.keypoints.split(','))
        p = run / x.facts
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(''.join(json.dumps(e) + '\n' for e in out))
        (p.with_suffix('.receipt.json')).write_text(json.dumps(dict(
            facts=len(out), sha256=fsha(p), calibration=fits, vp_row=VP_ROW, source=str(src.path),
            evidence_sha256=fsha(src.path / 'results/multiclass_evidence.jsonl'),
            nodes_sha256=fsha(src.path / 'workspace_nodes.json'),
            inputs={n: fsha(run / n) for n in x.tracks.split(',') + x.keypoints.split(',')},
            code_sha256={f: fsha(ROOT / 'scripts' / f) for f in ('stage2_pipeline.py', 'pose_facts.py', 'metric_facts.py',
                                                                  'heuristic_calibration.py')}), indent=1) + '\n')
        print('facts', len(out), fsha(p))
    else:
        qids = x.qids.split(',')
        table = {(e['kind'], e['qid'], e['person'], e['target'], e['n']): e for e in readrows(run / x.facts)}
        rep = score(src, qids, table, x.cohort)
        d = run / x.out
        d.mkdir(parents=True, exist_ok=True)
        (d / f'report_{x.cohort}.json').write_text(json.dumps(rep, indent=1) + '\n')
        md = table_md(rep)
        (d / f'report_{x.cohort}.md').write_text(md + '\n')
        print(md)
        print(json.dumps(rep['gate2'], indent=1))
