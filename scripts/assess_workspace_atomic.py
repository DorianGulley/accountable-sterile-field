"""Validate verification provenance and construct model-verified workspace nodes."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import workspace_atomic_verifier as V
import multiclass_rules as R


def fuse(detections):
    nodes={}
    for d in detections:
        tracks=nodes.setdefault(d['qid'],[]);track=None
        for candidate in tracks:
            if candidate['kind']!=d['kind']:continue
            a=candidate['detections'][0]['box'];b=d['box'];inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(1,(x[2]-x[0])*(x[3]-x[1]))
            if R.iou(a,b)>=.25 or inter/min(area(a),area(b))>=.6:track=candidate;break
        if track is None:track=dict(id='W'+str(len(tracks)),kind=d['kind'],sterile='T',detections=[]);tracks.append(track)
        track['detections'].append(d)
    for tracks in nodes.values():
        for track in tracks:track['box']=[statistics.median(d['box'][k] for d in track['detections']) for k in range(4)]
    return nodes


def assess(root):
    jobs=json.loads((root/'multiclass_inputs.json').read_text())['jobs'];items={j['id']:j for j in jobs};rows=[json.loads(s) for s in (root/'results/multiclass_evidence.jsonl').read_text().splitlines() if s.strip()];config=json.loads((root/'config.json').read_text())
    assert len(rows)==len(items)==len(jobs) and {r['id'] for r in rows}==set(items),'Incomplete verification'
    parent=json.loads((root/'parent_provenance.json').read_text())
    assert parent['evidence_sha256']==hashlib.sha256((root/'parent_workspace_evidence.jsonl').read_bytes()).hexdigest()
    assert parent['parent_inputs_sha256']==hashlib.sha256((root/'parent_workspace_inputs.json').read_bytes()).hexdigest()
    detections=[];decisions=[]
    for row in rows:
        j=items[row['id']];V.validate(row['observation'],j)
        assert row['signature']==V.sha(dict(job=j,spec=V.request_spec(j),model=config['model'],server=config['server_settings']))
        assert row['observation_sha256']==V.sha(row['observation'])
        assert row['worker_sha256']==hashlib.sha256((root/'worker.py').read_bytes()).hexdigest()
        assert row['client_sha256']==hashlib.sha256((root/'multiclass_client.py').read_bytes()).hexdigest()
        for im in V.images(j):assert hashlib.sha256((root/im['file']).read_bytes()).hexdigest()==im['sha256']
        supplied={x['id']:x for x in j['candidates']}
        for t in row['observation']['targets']:
            item=supplied[t['id']];accepted=t['field'] not in ['non_workspace','unclear'] and t['sterile']=='T' and t['matches_proposal']=='T'
            box=None;fraction=None
            if accepted:
                b=t['box'];rect=item['crop_rect'];box=[rect[0]+b[0]*(rect[2]-rect[0])/1000,rect[1]+b[1]*(rect[3]-rect[1])/1000,rect[0]+b[2]*(rect[2]-rect[0])/1000,rect[1]+b[3]*(rect[3]-rect[1])/1000];a=item['source_box'];inter=max(0,min(a[2],box[2])-max(a[0],box[0]))*max(0,min(a[3],box[3])-max(a[1],box[1]));fraction=inter/max(1,(box[2]-box[0])*(box[3]-box[1]));accepted=fraction>=.8
            decision=dict(qid=j['qid'],id=row['id']+':'+t['id'],source_proposal_id=item['source_proposal_id'],accepted=accepted,field=t['field'],sterile=t['sterile'],matches_proposal=t['matches_proposal'],refined_box=box,proposal_overlap_fraction=fraction,note=t['note']);decisions.append(decision)
            if accepted:detections.append(dict(qid=j['qid'],id=decision['id'],kind=t['field'],sterile='T',box=box,verification_observation_sha256=row['observation_sha256']))
    nodes=fuse(detections);report=dict(validated=len(rows),proposals=len(decisions),accepted=sum(d['accepted'] for d in decisions),rejected=sum(not d['accepted'] for d in decisions),nodes={q:len(ns) for q,ns in nodes.items()},decisions=decisions,physical_visual_audit_pending=True,provenance=dict(evidence_sha256=hashlib.sha256((root/'results/multiclass_evidence.jsonl').read_bytes()).hexdigest(),assessor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    (root/'verified_nodes.json').write_text(json.dumps(nodes,indent=2)+'\n');(root/'verification_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='decisions'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();assess(a.root.resolve())
