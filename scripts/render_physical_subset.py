"""Render all-class subset comparisons from the validated assessment JSON."""
import argparse,csv,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(root):
    out=root/'assessment';source=out/'report.json'
    if not source.exists():source=out/'development_report.json'
    report=json.loads(source.read_text());chosen=report['selection']['arm'];cohorts=[c for c in ['development','confirmation'] if c in report['cohorts']]
    arms=['original_baseline','baseline','flat','graph'];labels=['Original C4','Existing C supplement','New flat readout','New graph readout'];colors=['#cbd5e1','#64748b','#3b82f6','#15803d']
    fig,axs=plt.subplots(1,len(cohorts),figsize=(9*len(cohorts),6),squeeze=False,sharey=True)
    categories=list('ABCDE')+['Macro'];x=np.arange(len(categories));width=.19
    rows=[];changes=[];md=['# Multi-class subset results','',f'Selected readout: **{chosen}**. Confirmation evaluated: **{"confirmation" in cohorts}**.','']
    frozen=out/'selection_frozen.json'
    if frozen.exists() and not json.loads(frozen.read_text()).get('development_gate_passed',False):
        md += ['**Development gate failed.** Selected means the best rejected candidate; this is not a validated improvement.','']
    for ax,cohort in zip(axs[0],cohorts):
        data=report['cohorts'][cohort]
        for i,(arm,label,color) in enumerate(zip(arms,labels,colors)):
            a=data[arm];vals=[a['classes'][c]['f1'] or 0 for c in 'ABCDE']+[a['summary']['macro_f1'] or 0]
            bars=ax.bar(x+(i-1.5)*width,np.array(vals)*100,width,label=label,color=color)
            if arm==chosen:ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
            for c in 'ABCDE':rows.append(dict(cohort=cohort,arm=arm,**{'class':c},**a['classes'][c]))
        n=data['baseline']['summary']['people'];ax.set_title(f'{cohort.title()} · {n} people');ax.set_xticks(x,categories);ax.set_ylim(0,110);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
        ax.set_ylabel('F1 (%)')
        selected=data[chosen];base=data['baseline'];original=data['original_baseline']
        pct=lambda v:'N/A' if v is None else f'{v*100:.2f}%'
        md += [f'## {cohort.title()}','', '| Metric | Original C4 | Existing C supplement | Selected |','|---|---:|---:|---:|']
        for k,label in [('accuracy','Accuracy'),('macro_f1','Macro-F1'),('violation_precision','Violation precision'),('violation_recall','Violation recall'),('false_alarm_rate','False-alarm rate'),('class_correct_r50','Correct class + temporal IoU ≥0.5')]:md.append('| '+label+' | '+' | '.join(pct(a['summary'][k]) for a in [original,base,selected])+' |')
        md += ['', '| Class | Support | Original F1 | Existing F1 | Selected precision | Selected recall | Selected F1 |','|---|---:|---:|---:|---:|---:|---:|']
        for c in 'ABCDE':
            m=selected['classes'][c];md.append('| '+c+' | '+str(m['support'])+' | '+' | '.join(pct(v) for v in [original['classes'][c]['f1'],base['classes'][c]['f1'],m['precision'],m['recall'],m['f1']])+' |')
        comp=selected['comparison'];md += ['',f'New correct recoveries: {comp["recoveries"]}; incorrect corrections: {comp["incorrect_corrections"]}; newly added E false alarms: {comp["new_false_alarms"]}.','']
        changes.extend(dict(cohort=cohort,**c) for c in comp['changes'])
    handles,legend=axs[0,0].get_legend_handles_labels();fig.legend(handles,legend,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,.94));fig.suptitle('Subset classification: all five classes',y=.995,fontsize=16)
    fig.text(.5,.02,'Exploratory development cohort; no validated improvement.\nExisting C decisions preserved. Proximity is not calibrated feet.',ha='center',fontsize=9,color='#475569');fig.tight_layout(rect=[0,.08,1,.81])
    fig.savefig(out/'class_f1.png',dpi=200);fig.savefig(out/'class_f1.svg');plt.close(fig)
    for name,data in [('all_class_metrics.csv',rows),('selected_changes.csv',changes)]:
        if data:
            with (out/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    md += ['Macro-F1 gives A–E equal weight. Timing is scored separately; a correct class with poor localization is not complete event recovery.','']
    if 'confirmation_gate' in report:md += ['Confirmation gates: `'+json.dumps(report['confirmation_gate'],sort_keys=True)+'`.','',f'Broad A/B/D recovery gate: **{report["broad_gate"]}**.','']
    (out/'review.md').write_text('\n'.join(md));(out/'render_receipt.json').write_text(json.dumps(dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    print(out/'review.md')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();render(a.root.resolve())
