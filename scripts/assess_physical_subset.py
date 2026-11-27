"""Select a readout on development, freeze it, then score subset confirmation."""
import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path
import physical_multiclass_probe as P
import physical_multiclass_rules as R
import analyze_baseline as A


def development_gate(row,baseline,original):
    new=row['summary'];base=baseline['summary'];ref=original['summary'];comp=row['comparison']
    return dict(accuracy_over_existing=new['accuracy']>base['accuracy'],accuracy_over_original=new['accuracy']>ref['accuracy'],macro_f1_over_existing=new['macro_f1']>base['macro_f1'],macro_f1_over_original=new['macro_f1']>ref['macro_f1'],gain_outside_C=bool(set(comp['recovered_classes'])&set('ABD')),no_failure_class_f1_regression=all((row['classes'][k]['f1'] or 0)>=(baseline['classes'][k]['f1'] or 0) for k in 'ABCD'),precision_guard=comp['incorrect_corrections']<=comp['recoveries'])


def render_table(report):
    lines=['| Cohort | Arm | Accuracy | Macro F1 | A F1 | B F1 | C F1 | D F1 | E F1 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for cohort,arms in report['cohorts'].items():
        for arm,s in arms.items():
            vals=[s['summary']['accuracy'],s['summary']['macro_f1']]+[s['classes'][k]['f1'] for k in 'ABCDE']
            lines.append('| '+cohort+' | '+arm+' | '+' | '.join('—' if x is None else f'{x*100:.2f}%' for x in vals)+' |')
    return '\n'.join(lines)


def readrows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def assess(root,mode):
    config=json.load(open(root/'config.json'))
    inputs=json.load(open(root/'multiclass_inputs.json'))['jobs']
    results=root/'results'
    observations=readrows(results/'multiclass_evidence.jsonl')
    items={x['id']:x for x in inputs}
    assert len(items)==len(inputs)
    assert len({r['id'] for r in observations})==len(observations)==len(inputs),'Incomplete/duplicate observations'
    worker_hash=hashlib.sha256((root/'worker.py').read_bytes()).hexdigest()
    for r in observations:
        job=items[r['id']];P.validate(r['observation'],job)
        assert r['signature']==P.sha(dict(job=job,spec=P.request_spec(job),model=config['model'],server=config['server_settings']))
        assert r['observation_sha256']==P.sha(r['observation'])
        assert r['worker_sha256']==worker_hash
        assert r['client_sha256']==hashlib.sha256((root/'physical_probe_client.py').read_bytes()).hexdigest()
        for image in P.images(job):assert hashlib.sha256((root/image['file']).read_bytes()).hexdigest()==image['sha256']
    manifests=json.load(open(root/'focused_manifest.json'))
    protocol=json.loads((root/'protocol.json').read_text())
    diagnostic_qids=set(protocol['development_motion_diagnostic_qids'])
    development_qids={m['qid'] for m in manifests if m['cohort']=='development' and m['qid'] not in diagnostic_qids}
    development_digest=P.sha(sorted([r for r in observations if r['qid'] in development_qids],key=lambda r:r['id']))
    windows=pickle.load(open(root/'kit/data/inputs_full_min0.4.pkl','rb'))
    intervals=json.load(open(root/'kit/data/gold_intervals_full.json'))
    starting=Path(protocol['starting_predictions']);reference_path=Path(protocol['reference_predictions'])
    assert hashlib.sha256(starting.read_bytes()).hexdigest()==protocol['starting_predictions_sha256']
    assert hashlib.sha256(reference_path.read_bytes()).hexdigest()==protocol['reference_predictions_sha256']
    baseline={x['qid']:x for x in readrows(starting) if x['cond']=='C4'}
    reference={x['qid']:x for x in readrows(reference_path) if x['cond']=='C4'}
    out=root/'assessment';out.mkdir(exist_ok=True)
    def score(cohort,variant,original=False):
        selected=[m for m in manifests if (m['qid'] in diagnostic_qids if cohort=='development_motion_diagnostic' else m['cohort']==cohort and not(cohort=='development' and m['qid'] in diagnostic_qids))];qids={m['qid'] for m in selected}
        records=[];audits=[];graphs=[]
        for m in selected:
            q=m['qid'];base=json.loads((reference if original else baseline)[q]['text'])
            if variant:
                graph=R.build_graph(m,[x for x in inputs if x['qid']==q],[x for x in observations if x['qid']==q],variant['threshold'],variant['policy'])
                events=R.candidates(m,graph,variant['arm'],variant['min_support'])
                pred,audit=R.resolve(m,events,base);audits.extend([dict(qid=q,**x) for x in audit]);graphs.append(dict(qid=q,**graph))
            else:pred=base
            records.append(dict(qid=q,cond='C4',W=m['W'],text=json.dumps(pred)))
        people,units,failures=A.evaluate(records,{q:windows[q] for q in sorted(qids)},intervals,['C4'])
        metrics=A.summary(people,units);metrics['macro_f1']=sum((A.class_metrics(people,c)['f1'] or 0) for c in A.CLASSES)/len(A.CLASSES)
        return dict(summary=metrics,classes={c:A.class_metrics(people,c) for c in A.CLASSES},people=people,audit=audits,graphs=graphs,failures=failures)
    def compare(base,new):
        lookup={(r['qid'],r['person']):r for r in base['people']}
        changes=[dict(qid=r['qid'],person=r['person'],gold=r['gold'],before=lookup[r['qid'],r['person']]['prediction'],after=r['prediction']) for r in new['people'] if r['prediction']!=lookup[r['qid'],r['person']]['prediction']]
        return dict(changes=changes,recoveries=sum(x['after']==x['gold'] for x in changes),incorrect_corrections=sum(x['after']!=x['gold'] for x in changes),new_wrong_violation_class=sum(x['gold']!='E' and x['after']!=x['gold'] for x in changes),regressions=sum(x['before']==x['gold'] for x in changes),new_false_alarms=sum(x['gold']=='E' and x['after']!='E' for x in changes),recovered_classes=sorted({x['gold'] for x in changes if x['after']==x['gold']}))
    if mode=='select':
        if (out/'selection_frozen.json').exists():raise ValueError('Selection already frozen; do not overwrite after confirmation')
        base=score('development',None);grid=[]
        for t,p,arm in itertools.product([.1,.15,.25],['relaxed','corroborated'],['flat','graph']):
            for support in ([1] if arm=='flat' else [2,3]):
                v=dict(threshold=t,policy=p,arm=arm,min_support=support);s=score('development',v);c=compare(base,s)
                grid.append(dict(variant=v,summary=s['summary'],classes=s['classes'],comparison=c))
        # Accuracy and macro F1; prefer fewer new false alarms, then simpler flat arm.
        original=score('development',None,original=True)
        eligible=[x for x in grid if all(development_gate(x,base,original).values())]
        best=max(eligible or grid,key=lambda x:(x['summary']['accuracy'],x['summary']['macro_f1'],-x['comparison']['new_false_alarms'],x['variant']['arm']=='flat'))
        receipt=dict(chosen=best['variant'],development=best,grid=grid,evidence_sha256=hashlib.sha256((results/'multiclass_evidence.jsonl').read_bytes()).hexdigest(),development_evidence_sha256=development_digest,worker_sha256=worker_hash,readout_sha256=hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest(),assessor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),confirmation_used_for_selection=False)
        receipt['development_gate_passed']=bool(eligible)
        receipt['development_gates']=development_gate(best,base,original)
        receipt['development_baseline']=score('development',None)
        receipt['development_original_baseline']=score('development',None,original=True)
        receipt['starting_predictions_sha256']=protocol['starting_predictions_sha256']
        receipt['reference_predictions_sha256']=protocol['reference_predictions_sha256']
        nonconfirmation={m['qid'] for m in manifests if m['cohort']!='confirmation'}
        receipt['nonconfirmation_evidence_sha256']=P.sha(sorted([r for r in observations if r['qid'] in nonconfirmation],key=lambda r:r['id']))
        receipt['nonconfirmation_manifest_sha256']=P.sha(sorted([m for m in manifests if m['qid'] in nonconfirmation],key=lambda m:m['qid']))
        receipt['validator_sha256']=hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest()
        receipt['dependency_sha256']=dict(base_rules=hashlib.sha256(Path(R.BASE.__file__).read_bytes()).hexdigest(),client=hashlib.sha256((root/'physical_probe_client.py').read_bytes()).hexdigest(),pair_helper=hashlib.sha256(Path(P.PAIR.__file__).read_bytes()).hexdigest())
        (out/'selection_frozen.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(best,indent=2));return
    frozen=json.load(open(out/'selection_frozen.json'))
    assert frozen['development_evidence_sha256']==development_digest
    assert frozen['readout_sha256']==hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest()
    assert frozen['assessor_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert frozen['validator_sha256']==hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest()
    assert frozen['dependency_sha256']==dict(base_rules=hashlib.sha256(Path(R.BASE.__file__).read_bytes()).hexdigest(),client=hashlib.sha256((root/'physical_probe_client.py').read_bytes()).hexdigest(),pair_helper=hashlib.sha256(Path(P.PAIR.__file__).read_bytes()).hexdigest())
    nonconfirmation={m['qid'] for m in manifests if m['cohort']!='confirmation'}
    assert frozen['nonconfirmation_evidence_sha256']==P.sha(sorted([r for r in observations if r['qid'] in nonconfirmation],key=lambda r:r['id']))
    assert frozen['nonconfirmation_manifest_sha256']==P.sha(sorted([m for m in manifests if m['qid'] in nonconfirmation],key=lambda m:m['qid']))
    assert frozen['starting_predictions_sha256']==protocol['starting_predictions_sha256']
    assert frozen['reference_predictions_sha256']==protocol['reference_predictions_sha256']
    if mode=='confirm':
        assert frozen['development_gate_passed'],'Development gate failed; confirmation must remain reserved'
        preparation=json.loads((root/'confirmation_preparation_receipt.json').read_text())
        assert {m['qid'] for m in manifests if m['cohort']=='confirmation'}==set(preparation['qids'])
    report=dict(selection=frozen['chosen'],cohorts={},macro_f1_definition='Equal mean over A,B,C,D,E; undefined class F1 contributes zero.')
    for cohort in (['development','development_motion_diagnostic','confirmation'] if mode=='confirm' else ['development','development_motion_diagnostic']):
        base=score(cohort,None);arms={}
        for arm in ['flat','graph']:
            v=dict(frozen['chosen'],arm=arm,min_support=frozen['chosen']['min_support'] if arm==frozen['chosen']['arm'] else (2 if arm=='graph' else 1))
            s=score(cohort,v);s['comparison']=compare(base,s);arms[arm]=s
        report['cohorts'][cohort]=dict(original_baseline=score(cohort,None,original=True),baseline=base,**arms)
    if mode=='diagnose':
        report['confirmation_evaluated']=False
        (out/'development_report.json').write_text(json.dumps(report,indent=2)+'\n')
        table=render_table(report);(out/'development_comparison.md').write_text(table+'\n');print(table);return
    c=report['cohorts']['confirmation'];new=c[frozen['chosen']['arm']];base=c['baseline'];comp=new['comparison']
    report['confirmation_gate']=dict(accuracy_improved=new['summary']['accuracy']>base['summary']['accuracy'],macro_f1_improved=new['summary']['macro_f1']>base['summary']['macro_f1'],gain_outside_C=bool(set(comp['recovered_classes'])&set('ABD')),no_failure_class_f1_regression=all((new['classes'][k]['f1'] or 0)>=(base['classes'][k]['f1'] or 0) for k in 'ABCD'),precision_guard=comp['incorrect_corrections']<=comp['recoveries'])
    original=c['original_baseline']
    report['confirmation_gate'].update(accuracy_improved_over_original=new['summary']['accuracy']>original['summary']['accuracy'],macro_f1_improved_over_original=new['summary']['macro_f1']>original['summary']['macro_f1'])
    recovered=set().union(*(set(report['cohorts'][k][frozen['chosen']['arm']]['comparison']['recovered_classes']) for k in report['cohorts']))
    report['broad_gate']=all(report['confirmation_gate'].values()) and set('ABD')<=recovered
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    table=render_table(report)
    (out/'comparison.md').write_text(table+'\n')
    print(table);print('Gate:',report['confirmation_gate'],'Broad:',report['broad_gate'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['select','diagnose','confirm']);p.add_argument('root',type=Path);a=p.parse_args();assess(a.root.resolve(),a.mode)
