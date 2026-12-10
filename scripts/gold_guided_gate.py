"""Evaluate Gate 1 (protocol G1-G4) for every arm in saved diagnostic reports.

Usage: gold_guided_gate.py RUN report_dir [report_dir ...] --out gate_table.json
Baseline row in each report is the reference. G5 (provenance) is checked by the
fact scripts' receipts and recorded separately.
"""
import argparse
import json
from pathlib import Path


def evaluate(report):
    base = report['reports'][0]
    assert base['arm'] == 'baseline'
    bcov = {(p['qid'], p['person']) for p in base['positives'] if p['compatible'] and p['gold'] in 'ABD'}
    bs = base['summary']
    rows = []
    for a in report['reports'][1:]:
        s = a['summary']
        cov = {(p['qid'], p['person']) for p in a['positives'] if p['compatible'] and p['gold'] in 'ABD'}
        g4 = []
        for k, ps in (a.get('evidence') or {}).get('substituted', {}).items():
            for p in ps:
                c = s['predicate_distribution'].get(f"{k}.{p.split('<')[0]}", {})
                tot, kn = sum(c.values()), c.get('T', 0) + c.get('F', 0)
                g4.append(dict(predicate=f'{k}.{p}', known=round(kn / max(1, tot), 3), T=c.get('T', 0), F=c.get('F', 0),
                               ok=tot > 0 and kn / tot >= .5 and min(c.get('T', 0), c.get('F', 0)) >= .1 * kn))
        checks = dict(G1=s['ABD_compatible'] > bs['ABD_compatible'] and bcov <= cov,
                      G2=s['E_people_with_unsupported_chain'] <= bs['E_people_with_unsupported_chain'] and
                      s['E_unsupported_E_only_clips'] <= bs['E_unsupported_E_only_clips'],
                      G3=s['C_compatible'] >= bs['C_compatible'], G4=all(x['ok'] for x in g4))
        rows.append(dict(arm=a['arm'], ABD=f"{s['ABD_compatible']}/{s['ABD_support']}", by_class=s['positive_coverage'],
                         E=f"{s['E_people_with_unsupported_chain']}/{s['E_people']}", E_only=s['E_unsupported_E_only_clips'],
                         gained=sorted(cov - bcov), lost=sorted(bcov - cov), checks=checks, G4_detail=g4, passed=all(checks.values())))
    return dict(qids=report['qids'], baseline=dict(ABD=f"{bs['ABD_compatible']}/{bs['ABD_support']}",
                E=f"{bs['E_people_with_unsupported_chain']}/{bs['E_people']}", E_only=bs['E_unsupported_E_only_clips']), arms=rows)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('run', type=Path)
    a.add_argument('reports', nargs='+')
    a.add_argument('--out', default='gate_table.json')
    x = a.parse_args()
    out = {d: evaluate(json.loads((x.run / d / 'report.json').read_text())) for d in x.reports}
    (x.run / x.out).write_text(json.dumps(out, indent=1) + '\n')
    for d, t in out.items():
        print(f"== {d}  baseline ABD {t['baseline']['ABD']} E {t['baseline']['E']} E-only {t['baseline']['E_only']}")
        for r in t['arms']:
            fails = [k for k, v in r['checks'].items() if not v]
            print(f"  {r['arm']:<22} ABD {r['ABD']:<5} E {r['E']:<6} E-only {r['E_only']}  {'PASS' if r['passed'] else 'fail ' + ','.join(fails)}"
                  f"  gained={r['gained']} lost={r['lost']}")
