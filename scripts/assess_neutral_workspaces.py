"""Validate neutral visual facts and derive benchmark workspace designations."""
import argparse,hashlib,json,statistics
from pathlib import Path
import neutral_workspace_probe as P
import multiclass_rules as R


def designation(o):
    # Benchmark ontology, not a visual claim about microbial cleanliness.
    if o['label']=='instrument work surface' and o['visible_instruments']=='T' and o['horizontal_surface']=='T':return 'T'
    if o['label']=='operative patient site' and o['visible_patient_site']=='T':return 'T'
    return 'U'


def assess(root):
    config=json.loads((root/'config.json').read_text());jobs=json.loads((root/'all_inputs.json').read_text())['jobs'];items={j['id']:j for j in jobs};rows=[json.loads(s) for s in (root/'results/multiclass_evidence.jsonl').read_text().splitlines() if s.strip()]
    assert len(rows)==len(jobs)==len(items) and {r['id'] for r in rows}==set(items),'Incomplete neutral observations'
    detections=[]
    for row in rows:
        j=items[row['id']];P.validate(row['observation'],j)
        assert row['signature']==P.sha(dict(job=j,spec=P.request_spec(j),model=config['model'],server=config['server_settings']))
        assert row['observation_sha256']==P.sha(row['observation'])
        assert row['worker_sha256']==hashlib.sha256((root/'worker.py').read_bytes()).hexdigest()
        assert row['client_sha256']==hashlib.sha256((root/'physical_probe_client.py').read_bytes()).hexdigest()
        assert hashlib.sha256((root/j['image']['file']).read_bytes()).hexdigest()==j['image']['sha256']
        if j.get('control'):continue
        for index,o in enumerate(row['observation']['objects']):
            if o['label']=='unclear':continue
            b=o['bbox_2d'];r=j['rect'];box=[r[0]+b[0]*(r[2]-r[0])/1000,r[1]+b[1]*(r[3]-r[1])/1000,r[0]+b[2]*(r[2]-r[0])/1000,r[1]+b[3]*(r[3]-r[1])/1000]
            detections.append(dict(qid=j['qid'],id=row['id']+':'+str(index),kind=o['label'],box=box,sterile=designation(o),physical_attributes={k:o[k] for k in P.ATTRS},bounds_quality='proposal_roi' if b==[0,0,1000,1000] else 'grounded_box',observation_sha256=row['observation_sha256']))
    nodes={}
    for d in detections:
        tracks=nodes.setdefault(d['qid'],[]);track=None
        for candidate in tracks:
            if candidate['kind']!=d['kind']:continue
            a=candidate['detections'][0]['box'];b=d['box'];inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(1,(x[2]-x[0])*(x[3]-x[1]))
            if R.iou(a,b)>=.25 or inter/min(area(a),area(b))>=.6:track=candidate;break
        if track is None:track=dict(id='W'+str(len(tracks)),kind=d['kind'],detections=[]);tracks.append(track)
        track['detections'].append(d)
    for tracks in nodes.values():
        for n in tracks:
            positive=[d for d in n['detections'] if d['sterile']=='T'];fine=[d for d in (positive or n['detections']) if d['bounds_quality']=='grounded_box'];chosen=fine or positive or n['detections'];n['box']=[statistics.median(d['box'][k] for d in chosen) for k in range(4)];n['sterile']='T' if positive else 'U';n['bounds_quality']='grounded_box' if fine else 'proposal_roi'
            n['designation_rule']='Identified instrument working surface + visible instruments + horizontal support, or visible operative patient site. Benchmark field-role interpretation; not measured sterility.'
    (root/'workspace_rois.json').write_text(json.dumps(nodes,indent=2)+'\n')
    receipt=dict(validated=len(rows),scenes=len(nodes),detections=len(detections),nodes={q:len(ns) for q,ns in nodes.items()},known_designations=sum(n['sterile']=='T' for ns in nodes.values() for n in ns),unknown_designations=sum(n['sterile']=='U' for ns in nodes.values() for n in ns),physical_audit_pending=True,nodes_sha256=hashlib.sha256((root/'workspace_rois.json').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root/'node_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();assess(a.root.resolve())
