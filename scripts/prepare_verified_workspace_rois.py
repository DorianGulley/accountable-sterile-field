"""Retain verified object identities without pretending coarse ROIs are tight boxes.

Unknown sterility remains unknown. Coarse regions require visual corroboration
for positive proximity; no class labels participate in this transformation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import assess_workspace_verification as STRICT
import multiclass_rules as R


def prepare(root):
    STRICT.assess(root)
    jobs=json.loads((root/'multiclass_inputs.json').read_text())['jobs'];items={j['id']:j for j in jobs};rows=[json.loads(s) for s in (root/'results/multiclass_evidence.jsonl').read_text().splitlines()];detections=[]
    for row in rows:
        j=items[row['id']];supplied={c['id']:c for c in j['candidates']}
        for t in row['observation']['targets']:
            if t['field'] in ['non_workspace','unclear'] or t['matches_proposal']!='T':continue
            c=supplied[t['id']];rect=c['crop_rect'];b=t['box'];refined=[rect[0]+b[0]*(rect[2]-rect[0])/1000,rect[1]+b[1]*(rect[3]-rect[1])/1000,rect[0]+b[2]*(rect[2]-rect[0])/1000,rect[1]+b[3]*(rect[3]-rect[1])/1000];a=c['source_box'];inter=max(0,min(a[2],refined[2])-max(a[0],refined[0]))*max(0,min(a[3],refined[3])-max(a[1],refined[1]));area=max(0,refined[2]-refined[0])*max(0,refined[3]-refined[1]);precise=area>0 and inter/area>=.8 and b!=[0,0,1000,1000]
            detections.append(dict(qid=j['qid'],kind=t['field'],id=row['id']+':'+t['id'],box=refined if precise else a,bounds_quality='refined_roi' if precise else 'proposal_roi',sterile=t['sterile'],verification_observation_sha256=row['observation_sha256'],source_proposal_id=c['source_proposal_id']))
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
        for track in tracks:
            fine=[d for d in track['detections'] if d['bounds_quality']=='refined_roi'];chosen=fine or track['detections'];track['box']=[statistics.median(d['box'][k] for d in chosen) for k in range(4)];track['bounds_quality']='refined_roi' if fine else 'proposal_roi';known={d['sterile'] for d in track['detections'] if d['sterile']!='U'};track['sterile']=next(iter(known)) if len(known)==1 else 'U'
    (root/'workspace_rois.json').write_text(json.dumps(nodes,indent=2)+'\n')
    receipt=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),verified_objects=len(detections),nodes={q:len(ns) for q,ns in nodes.items()},coarse_nodes=sum(n['bounds_quality']=='proposal_roi' for ns in nodes.values() for n in ns),unknown_sterility_nodes=sum(n['sterile']=='U' for ns in nodes.values() for n in ns),policy='Known object identity and matching proposal required. Keep U/F sterility as supplied; no conversion to T. Unrefined geometry remains a proposal ROI and needs visual proximity corroboration.',physical_audit_pending=True,nodes_sha256=hashlib.sha256((root/'workspace_rois.json').read_bytes()).hexdigest())
    (root/'roi_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();prepare(a.root.resolve())
