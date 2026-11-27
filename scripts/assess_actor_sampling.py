"""Replay predeclared sampling policies over independently sensed contact frames."""
import argparse
import json
import pickle
from pathlib import Path
import sys

import actor_contact_probe as P
import analyze_baseline as A


def assess(root):
    sys.path.insert(0, str(root))
    import trial_visual_api as F
    if not (root/'sampling_policy_before_assessment.json').exists():
        raise ValueError('Missing recorded sampling policy')
    # This validates every observation and checks completion before any replay.
    P.analyze(root)
    original_report=json.loads((root/'analysis/paired_report.json').read_text())
    if not original_report['assessment_is_final']:
        raise ValueError('Sampling replay requires a completed validated run')
    manifests=json.loads((root/'focused_manifest.json').read_text())
    verification=json.loads((root/'config.json').read_text()).get('sensor_mode')=='contact_verification'
    rows=F.rows(root/'results/actor_contact_evidence.jsonl')
    with (root/'kit/data/inputs_full_min0.4.pkl').open('rb') as f:
        allwindows=pickle.load(f)
    windows={m['qid']:allwindows[m['qid']] for m in manifests}
    intervals=json.loads((root/'kit/data/gold_intervals_full.json').read_text())
    baseline={r['qid']:r for r in F.rows(root.parent/'full-v2-001/results/out_qwen_bf16.jsonl') if r['cond']=='C4' and r['qid'] in windows}
    reports={}
    for policy in ['dense','six','six_plus_neighbors']:
        predictions=[];support=[];queried=set()
        for m in manifests:
            obj=json.loads(baseline[m['qid']]['text'])
            coarse={m['frames'][round(i*(len(m['frames'])-1)/5)]['n'] for i in range(6)}
            for person in m['ids']:
                own=[r for r in rows if r['qid']==m['qid'] and r['person']==person and r['arm']=='torso']
                selected={f['n'] for f in m['frames']} if policy=='dense' else set(coarse)
                if policy=='six_plus_neighbors':
                    for r in own:
                        o=r['observation']
                        if r['n'] in coarse and o['field'] in {'back_table','mayo_stand','operative_patient_field'} and 'T' in (o['handling'],o['surface_touch']):
                            selected.update([r['n']-1,r['n']+1])
                chosen=[r for r in own if r['n'] in selected]
                queried.update(r['id'] for r in chosen)
                target_manifest=dict(m,ids=[person],frames=[f for f in m['frames'] if f['n'] in selected])
                spans=P.contact_spans(chosen,target_manifest,verification)
                if person in spans and obj.get(person,{}).get('class')=='E':
                    event=spans[person]
                    obj[person]={k:event[k] for k in ['class','start_s','end_s']}
                    support.append(dict(qid=m['qid'],person=person,**event))
            predictions.append(dict(baseline[m['qid']],text=json.dumps(obj)))
        p,u,_=A.evaluate(predictions,windows,intervals,['C4'])
        cohorts={m['qid']:m.get('eval_cohort','diagnostic') for m in manifests}
        reports[policy]=dict(queries=len(queried),metrics=A.summary(p,u),c_metrics=A.class_metrics(p,'C'),support=support,
            corrections=[dict(qid=r['qid'],person=r['person'],gold=r['gold'],prediction=r['prediction'],tiou=r['tiou']) for r in p if any(s['qid']==r['qid'] and s['person']==r['person'] for s in support)],
            cohort_metrics={cohort:A.summary([x for x in p if cohorts[x['qid']]==cohort],[x for x in u if cohorts[x['qid']]==cohort]) for cohort in set(cohorts.values())})
    (root/'analysis/sampling_report.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    assess(parser.parse_args().root.resolve())
