"""Identical A–D class rules over shared, fixed workspace identities."""
import multiclass_rules as BASE
candidates=BASE.candidates
resolve=BASE.resolve
zone_classes=BASE.zone_classes


def consensus(values):
    known={v for v in values if v!='U'}
    return next(iter(known)) if len(known)==1 else 'U'


def build_graph(manifest,inputs,rows,threshold=.15,policy='relaxed'):
    pairs=[x for x in inputs if x['task']=='pair'];pairrows=[x for x in rows if x['task']=='pair']
    g=BASE.build_graph(manifest,pairs,pairrows,threshold,policy)
    items={x['id']:x for x in inputs};nodes={x['id']:x for x in manifest.get('workspace_nodes',[])}
    initial={k:[d['sterile'] for d in v.get('detections',[])] or [v['sterile']] for k,v in nodes.items()}
    values={k:list(v) for k,v in initial.items()};edges=[]
    for row in rows:
        if row['task']!='zone':continue
        j=items[row['id']];o=row['observation']
        if o['actor_visible']!='T':continue
        supplied={x['id']:x for x in j['workspaces']}
        for target in o['targets']:
            wid=target['workspace_id'];node=nodes[wid]
            if supplied[wid]['box']!=node['box']:raise ValueError('Workspace binding changed')
            ratio=BASE.box_gap(j['person_box'],node['box'])/max(1,j['person_box'][3]-j['person_box'][1])
            values[wid].append(target['sterile'])
            near_policy='corroborated' if node.get('bounds_quality')=='proposal_roi' else policy
            edges.append(dict(person=j['person'],target=wid,n=j['n'],t=j['t'],sterile=consensus(initial[wid]+[target['sterile']]),near=BASE.near(ratio,target['visual_close'],threshold,near_policy),gap_ratio=ratio,bounds_quality=node.get('bounds_quality','refined_roi'),back=target['back_faces'],contact=target['contact'],handling=target['instrument_handling'],object_belongs=target['object_belongs'],clothing=o['clothing'],outside=BASE.outside_at(manifest,j['person'],j['t']),id=row['id']+':'+wid))
    g['zone_edges']=edges;g['workspace_sterility']={k:consensus(v) for k,v in values.items()};g['nodes'] += [dict(id=k,type='workspace',kind=v['kind'],box=v['box']) for k,v in nodes.items()]
    g['grounding']='Shared actor-free workspace proposals and typed IDs, identical in both arms; temporal/consensus readout is the ablation.'
    return g
