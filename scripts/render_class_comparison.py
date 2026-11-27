"""Render paired all-class evaluation tables and publication-ready F1 plots."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def pct(value):
    return 'N/A' if value is None else f'{100*value:.2f}%'


def delta(value):
    return 'N/A' if value is None else f'{100*value:+.2f} pp'


def render(root):
    sections=[]
    sources={}
    for scope,title in [('full','Full dataset'),('test','Held-out test sessions')]:
        path=root/scope/'latest/comparison.json'
        data=json.loads(path.read_text());sources[scope]=hashlib.sha256(path.read_bytes()).hexdigest()
        classes=[r for r in data['per_class'] if r['condition']=='C4']
        aggregates=[r for r in data['aggregates'] if r['condition']=='C4']
        metrics={r['metric']:r for r in aggregates}
        summary=data['summaries']['C4'];y=np.arange(len(classes))
        fig,(left,right)=plt.subplots(1,2,figsize=(13,6.2),gridspec_kw={'width_ratios':[1.35,1]})
        fig.patch.set_facecolor('white')
        for ax in [left,right]:
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(axis='y',length=0)
            ax.grid(axis='x',color='#e6e8eb',linewidth=.7,zorder=0)
            ax.set_axisbelow(True)
        left.barh(y-.17,[100*r['baseline_f1'] for r in classes],height=.3,color='#345e9e',label='Baseline C4')
        left.barh(y+.17,[100*r['latest_f1'] for r in classes],height=.3,color='#d48028',label='Latest hybrid')
        for i,r in enumerate(classes):
            for off,key in [(-.17,'baseline_f1'),(.17,'latest_f1')]:
                left.text(100*r[key]+.8,i+off,f'{100*r[key]:.2f}',va='center',fontsize=9)
        left.set_yticks(y,[f'{r["class_label"]}  (n={r["support"]:,})' for r in classes])
        left.invert_yaxis();left.set_xlim(0,105);left.set_xticks([0,25,50,75,100])
        left.set_xlabel('Class F1 (%)');left.set_title('All five classes',loc='left',fontweight='bold',pad=15)
        fig.legend(*left.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.115,.925),ncol=2,frameon=False,fontsize=9)
        values=[100*r['delta_f1'] for r in classes]
        colors=['#18775b' if x>1e-10 else '#b84646' if x< -1e-10 else '#929aa5' for x in values]
        right.barh(y,values,height=.5,color=colors)
        right.scatter([0 if abs(x)<1e-10 else x for x in values],y,c=colors,s=18,zorder=3)
        for i,x in enumerate(values):
            right.text(x+.7 if x>0 else .7,i,f'{x:+.2f}',ha='left',va='center',fontsize=10,color=colors[i])
        right.axvline(0,color='#5b6573',linewidth=.8);right.set_yticks(y,[r['class_label'] for r in classes])
        right.invert_yaxis();right.set_xlim(-4,max(35,max(values)+6));right.set_xlabel('F1 change (percentage points)')
        right.set_title('Which classes changed?',loc='left',fontweight='bold',pad=15)
        fig.suptitle(f'{title} · {summary["latest"]["people"]:,} person-window evaluations',fontsize=15,fontweight='bold',x=.05,ha='left')
        fig.text(.05,.025,f'Macro-F1: {pct(metrics["macro_f1"]["baseline"])} → {pct(metrics["macro_f1"]["latest"])}  ({delta(metrics["macro_f1"]["delta"])})'
                 f'     Overall accuracy: {pct(metrics["accuracy"]["baseline"])} → {pct(metrics["accuracy"]["latest"])}',fontsize=10)
        fig.subplots_adjust(left=.12,right=.97,top=.77,bottom=.16,wspace=.32)
        for suffix in ['png','svg']:fig.savefig(root/f'{scope}_class_f1.{suffix}',dpi=180,facecolor='white')
        plt.close(fig)
        rows=''.join(f'<tr><td>{html.escape(r["label"])}</td><td>{pct(r["baseline"])}</td><td>{pct(r["latest"])}</td>'
                     f'<td class="{r["change"]}">{delta(r["delta"])} · {r["change"]}</td></tr>' for r in aggregates)
        per_class=''
        for r in classes:
            cells=''.join(f'<td>{pct(r["baseline_"+m])} → {pct(r["latest_"+m])}</td>' for m in ['precision','recall','f1'])
            per_class+=f'<tr><td>{r["class_label"]}</td><td>{r["support"]:,}</td>{cells}<td class="{r["change_f1"]}">{delta(r["delta_f1"])}</td></tr>'
        changes=data['changes']['C4']
        sections.append(f'''<section><h2>{title}</h2>
<p>{summary['latest']['expected_units']:,} windows; {summary['latest']['people']:,} labeled person-window evaluations.
{changes['newly_correct']} newly correct, {changes['newly_wrong']} newly wrong, {changes['wrong_to_wrong']} changed but still wrong.</p>
<img src="{scope}_class_f1.png" alt="Baseline and latest F1 for classes A through E, with per-class changes">
<h3>Aggregate metrics</h3><table><thead><tr><th>Metric</th><th>Baseline</th><th>Latest</th><th>Change</th></tr></thead><tbody>{rows}</tbody></table>
<h3>Every class: precision, recall and F1</h3><p>Each cell is baseline → latest. E means no violation.</p>
<table><thead><tr><th>Class</th><th>Gold support</th><th>Precision</th><th>Recall</th><th>F1</th><th>F1 change</th></tr></thead><tbody>{per_class}</tbody></table>
<p><a href="{scope}/latest/per_class_comparison.csv">Per-class comparison CSV</a> ·
<a href="{scope}/latest/aggregate_comparison.csv">Aggregate comparison CSV</a> ·
<a href="{scope}/baseline/confusion_matrix.csv">Baseline confusion matrix</a> ·
<a href="{scope}/latest/confusion_matrix.csv">Latest confusion matrix</a> ·
<a href="{scope}/latest/confusion_changes.csv">Confusion changes</a></p></section>''')
    document='''<!doctype html><html lang="en"><meta charset="utf-8"><title>All-class benchmark comparison</title>
<style>body{font:16px/1.55 system-ui,sans-serif;color:#1c2939;margin:40px auto;max-width:1180px;padding:0 24px;background:#fafbfc}h1,h2,h3{line-height:1.2}section{background:white;padding:24px;margin:28px 0;border:1px solid #dfe5ec;border-radius:10px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:9px 10px;border-bottom:1px solid #e2e6ec;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#f1f4f8}img{width:100%;height:auto}.improved{color:#137052}.declined{color:#ac3434}.unchanged,.undefined{color:#66717e}a{color:#345e9e}code{background:#edf0f5;padding:2px 5px}</style>
<h1>All-class evaluation: baseline C4 vs latest hybrid</h1>
<p>The latest run covers the full kit: <strong>2,840 windows and 20,023 person-window evaluations</strong>. Its 40,264 new visual queries target eligible baseline-E cases. The output retains all other C4 predictions and is scored across A–E. This is not a rerun of the other prompt conditions C0–C3/C4g.</p>
<p><strong>Result:</strong> C improved, A/B/D were unchanged, and E recall/F1 declined. More rare violations were recovered, but extra false alarms lowered overall accuracy. The held-out comparison is reported separately; no test-based retuning was performed.</p>
<h2>What macro-F1 means</h2>
<p>Precision asks “of predictions for this class, how many were correct?” Recall asks “of true cases of this class, how many were found?” F1 balances the two: <code>F1 = 2TP / (2TP + FP + FN)</code>.</p>
<p><code>Macro-F1 = (F1_A + F1_B + F1_C + F1_D + F1_E) / 5</code>. Each class contributes 20%, regardless of how common it is. E has 19,419 examples and C only 60, but they have equal weight in macro-F1. Overall accuracy instead weights each person-window equally. That is why macro-F1 can improve while accuracy falls.</p>
<p>Class F1 does not assess event timing. “Correct class and temporal IoU ≥ 0.5” is a separate timing-aware metric. Rates below use a 0–100% scale; changes are percentage points. Green means better, red worse; lower false-alarm/invalid rates are better. Repeated and overlapping windows are not independent observations; these are descriptive comparisons, not significance tests. Full-set scoring retains nine inherited formatting-invalid windows in both arms; seven are in the held-out test set.</p>
'''+''.join(sections)+'</html>'
    (root/'report.html').write_text(document)
    (root/'render_provenance.json').write_text(json.dumps(dict(comparison_sha256=sources,renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),matplotlib=matplotlib.__version__),indent=2)+'\n')
    print(root/'report.html')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    render(parser.parse_args().root.resolve())
