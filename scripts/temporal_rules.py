#!/usr/bin/env python3
"""Offline C4 temporal graph pilot. No model calls; unresolved people remain abstentions.

Each edge preserves T/F/U, source, citations and part identity. Rules join only
same-target facts over positive-duration overlapping intervals. No cross-part merge.
E is deliberately not inferred: assessed coverage is not exhaustive negative evidence.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import evidence_c4 as E

VERSION = 'temporal-rules-c4-pilot-v2'
RULES = {
    'A': [('target_zone_is_sterile', 'T'), ('within_one_foot', 'T'), ('back_faces_zone', 'T')],
    'B': [('target_zone_is_sterile', 'T'), ('within_one_foot', 'T'), ('contact', 'F'), ('origin_unsterile', 'T')],
    'C': [('target_zone_is_sterile', 'T'), ('contact_or_entry', 'T'), ('origin_unsterile', 'T')],
    'D': [('within_one_foot', 'T'), ('passing', 'T'), ('front_faces_other_back', 'T')],
}


def truth(facts, predicate):
    values = {f['value'] for f in facts if f['predicate'] == predicate and f['value'] != 'U'}
    return next(iter(values)) if len(values) == 1 else 'U'


def either(a, b):
    return 'T' if 'T' in (a, b) else ('F' if a == b == 'F' else 'U')


def decide(m, record):
    """Return auditable graph and decisions; inputs must already be validated."""
    edges, events = [], {p: [] for p in m['ids']}
    for part in record['parts']:
        raw_facts = part['facts']
        if record.get('extraction_provenance', {}).get('evidence_quality_contract', 0) >= 3:
            import graph_evidence_contract as G
            raw_facts = raw_facts + G.context_facts(m, part, raw_facts)
        facts = [dict(f, fact_id=part['part_id'] + ':' + f['fact_id'], part_id=part['part_id'])
                 for f in raw_facts]
        edges.extend(facts)
        for person in m['ids']:
            own = [f for f in facts if f['person'] == person]
            targets = sorted({(f['target_type'], f['target']) for f in own
                              if f['predicate'] != 'person_in_unsterile_zone'})
            # Partition time instead of taking a Cartesian product of evidence records.
            bounds = sorted({part['a'], part['b']} | {f[k] for f in own for k in ('start_s', 'end_s')})
            for kind, target in targets:
                for start, end in itertools.pairwise(bounds):
                    active = [f for f in own if f['start_s'] <= start and f['end_s'] >= end]
                    relevant = [f for f in active if f['target_type'] == kind and f['target'] == target]
                    origins = [f for f in active if f['predicate'] == 'person_in_unsterile_zone'
                               and f['target'] != target]
                    values = {pred: truth(relevant, pred) for pred in E.BASE_SCHEMA['$defs']['fact']['properties']['predicate']['enum']}
                    # Origin identities are separate from the sterile target. Conflicting
                    # simultaneous zone-membership claims remain unknown.
                    values['origin_unsterile'] = truth(origins, 'person_in_unsterile_zone')
                    values['contact_or_entry'] = either(values['contact'], values['enters_zone'])
                    # A crossing may follow an observed outside state rather than
                    # overlap it. Only an explicit visual entry can use this short,
                    # sample-scale transition bridge; contact and B cannot.
                    preceding = []
                    if values['enters_zone'] == 'T' and values['origin_unsterile'] != 'T':
                        entry_start = min(f['start_s'] for f in relevant
                                          if f['predicate'] == 'enters_zone' and f['value'] == 'T')
                        preceding = [f for f in own if f['predicate'] == 'person_in_unsterile_zone'
                                     and f['target'] != target and 0 <= entry_start-f['end_s'] <= 0.400001]
                    values['crossing_origin_unsterile'] = (truth(preceding, 'person_in_unsterile_zone')
                        if preceding else values['origin_unsterile'])
                    for label, requirements in RULES.items():
                        if (label == 'D') != (kind == 'person'):
                            continue
                        if all(values['crossing_origin_unsterile' if label == 'C' and pred == 'origin_unsterile' else pred] == expected
                               for pred, expected in requirements):
                            predicates = {p for p, _ in requirements}
                            if 'contact_or_entry' in predicates:
                                predicates.update(['contact', 'enters_zone'])
                            used = [f for f in relevant if f['predicate'] in predicates]
                            if 'origin_unsterile' in predicates:
                                used += origins + (preceding if label == 'C' else [])
                            event = dict(person=person, target_type=kind, target=target, part_id=part['part_id'],
                                         **{'class': label}, start_s=start, end_s=end,
                                         fact_ids=sorted(f['fact_id'] for f in used),
                                         sources=sorted({f['source'] for f in used}),
                                         evidence_times=sorted({frame['t'] for frame in next(p for p in m['parts'] if p['part_id'] == part['part_id'])['frames']
                                             if start <= frame['t'] <= end and any(frame['frame_id'] in f['frame_ids'] for f in used)}))
                            events[person].append(event)
    decisions = {}
    for person, candidates in events.items():
        # Adjacent segments may be reunited only within the same part, class and target.
        merged = []
        for event in sorted(candidates, key=lambda e: (e['class'], e['part_id'], e['target_type'], e['target'], e['start_s'])):
            key = ('class', 'part_id', 'target_type', 'target')
            if merged and all(merged[-1][k] == event[k] for k in key) and merged[-1]['end_s'] == event['start_s']:
                merged[-1]['end_s'] = event['end_s']
                merged[-1]['fact_ids'] = sorted(set(merged[-1]['fact_ids'] + event['fact_ids']))
                merged[-1]['sources'] = sorted(set(merged[-1]['sources'] + event['sources']))
                merged[-1]['evidence_times'] = sorted(set(merged[-1]['evidence_times'] + event['evidence_times']))
            else:
                merged.append(dict(event))
        # Multiple targets do not create an ambiguous class when the same
        # behavior is supported over one connected interval in the same part.
        # Keep every original candidate in the graph for inspection.
        groups = sorted(merged, key=lambda e: e['start_s'])
        if len(groups) > 1 and len({(e['class'], e['part_id']) for e in groups}) == 1:
            end = groups[0]['end_s']
            connected = True
            for e in groups[1:]:
                connected &= e['start_s'] <= end
                end = max(end, e['end_s'])
            if connected:
                combined = dict(groups[0], end_s=end,
                                evidence_times=sorted({t for e in groups for t in e['evidence_times']}))
                groups = [combined]
        if len(groups) == 1 and len(groups[0]['evidence_times']) >= 2:
            event = groups[0]
            decisions[person] = dict(status='supported', prediction={k: event[k] for k in ('class', 'start_s', 'end_s')},
                                     candidates=merged, reason='one supported class over a connected interval; observation-span timing')
        else:
            decisions[person] = dict(status='abstain', prediction=None, candidates=merged,
                                     reason=('multiple_supported_events' if len(merged) > 1 else
                                             'insufficient_temporal_evidence' if merged else 'insufficient_evidence_or_timing'))
    nodes = ([dict(id=p, type='person') for p in m['ids']] +
             [dict(id=z, type='zone') for z in sorted({f['target'] for f in edges if f['target_type'] == 'zone'})])
    return dict(qid=m['qid'], W=m['W'], context=m['context'],
                coverage_by_part={p['part_id']: p['coverage'] for p in record['parts']},
                nodes=nodes, edges=edges, decisions=decisions)


def validate_record(m, record):
    if record.get('input_sha256') != m['input_sha256'] or not record.get('extraction_provenance'):
        raise ValueError(f'{m["qid"]}: missing or mismatched extraction provenance')
    if record.get('evidence_sha256') != E.sha(record['parts']):
        raise ValueError(f'{m["qid"]}: evidence checksum mismatch')
    if [p['part_id'] for p in record['parts']] != [p['part_id'] for p in m['parts']]:
        raise ValueError(f'{m["qid"]}: part mismatch')
    quality = int(record['extraction_provenance'].get('evidence_quality_contract', 0))
    for saved, part in zip(record['parts'], m['parts']):
        obj = {k: saved[k] for k in ('coverage', 'facts')}
        errors = E.schema_errors(obj, E.evidence_schema(m, part, quality=quality))
        if not errors:
            errors += E.evidence_invariants(m, part, quality=quality)(obj)
        if (saved['a'], saved['b']) != (part['a'], part['b']) or errors:
            raise ValueError(f'{m["qid"]}: invalid evidence: {errors}')


def run(manifests_path, evidence_path, out):
    manifests = E.index_rows(E.read_jsonl(manifests_path))
    if not manifests:
        raise ValueError('Empty manifest selection')
    records = E.index_rows(E.read_jsonl(evidence_path))
    if records.keys() - manifests.keys():
        raise ValueError('Evidence includes unknown windows')
    graphs, scoring = [], []
    supported = total = 0
    for qid, m in manifests.items():
        E.check_manifest(m)
        record = records.get(qid)
        if record:
            validate_record(m, record)
            graph = decide(m, record)
        else:
            graph = dict(qid=qid, W=m['W'], nodes=[], edges=[], decisions={p: dict(
                status='abstain', prediction=None, candidates=[], reason='missing_or_failed_extraction') for p in m['ids']})
        graph.update(input_sha256=m['input_sha256'], rule_version=VERSION,
                     extraction_provenance=record.get('extraction_provenance') if record else None,
                     evidence_sha256=record.get('evidence_sha256') if record else None)
        graphs.append(graph)
        predictions = {p: d['prediction'] for p, d in graph['decisions'].items() if d['status'] == 'supported'}
        total += len(m['ids']); supported += len(predictions)
        # Unresolved people are absent from text, never E. Existing strict scoring
        # will mark this incomplete window invalid, retaining its denominator.
        row = dict(qid=qid, custom_id=f'{qid}|C4', cond='C4', W=m['W'], arm='temporal-rules-c4',
                   text=json.dumps(predictions), finish='stop', rule_version=VERSION)
        if len(predictions) != len(m['ids']):
            row['abstained_people'] = len(m['ids']) - len(predictions)
        scoring.append(row)
    sources = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (manifests_path, evidence_path, Path(__file__)) if p.exists()}
    summary = dict(rule_version=VERSION, windows=len(manifests), expected_people=total,
                   supported_people=supported, abstained_people=total-supported, coverage=supported/total if total else 0,
                   fully_resolved_windows=sum(not r.get('abstained_people') for r in scoring),
                   input_sha256=sources, policy='No E inference; conflicts/unknown/timing abstain; no cross-part merging')
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('temporal_graphs.jsonl', graphs), ('out_arm-temporal-rules-c4.jsonl', scoring)]:
        E.durable_write(out / name, ''.join(json.dumps(r) + '\n' for r in rows).encode())
    E.durable_write(out / 'temporal_rules_summary.json', (json.dumps(summary, indent=2)+'\n').encode())
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifests', required=True, type=Path)
    ap.add_argument('--evidence', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(run(args.manifests, args.evidence, args.out), indent=2))


if __name__ == '__main__':
    main()
