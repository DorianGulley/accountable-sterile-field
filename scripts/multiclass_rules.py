"""Shared, uncertainty-preserving A–D readouts over frozen visual observations.

The proximity predicate is an exploratory 2D gap/person-height proxy, not feet.
Flat and temporal/graph arms consume exactly the same evidence and class rules.
"""
import math

FIELDS={'back_table','mayo_stand','patient_field'}


def box_gap(a,b):
    return math.hypot(max(0,b[0]-a[2],a[0]-b[2]),max(0,b[1]-a[3],a[1]-b[3]))


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1])
    return inter/max(1,area(a)+area(b)-inter)


def near(ratio,visual,threshold=.15,policy='relaxed'):
    """Never relabel this visual proxy as a calibrated one-foot measurement."""
    if ratio is None:return 'U'
    geometric='T' if ratio<=threshold else 'F' if ratio>=2*threshold else 'U'
    if (geometric,visual) in [('T','F'),('F','T')]:return 'U'
    if policy=='corroborated' and geometric=='T' and visual!='T':return 'U'
    return geometric


def zone_classes(f):
    if f.get('target_supported','T')!='T':return []
    if f['sterile']!='T':return []
    classes=[]
    if f['near']=='T' and f['back']=='T':classes.append('A')
    if f['outside']=='T' and f['near']=='T' and f['contact']=='F' and f['handling']=='F':classes.append('B')
    # This is the previous conservative C guard, not a rule for A/B/D attire.
    if (f['outside']=='T' and f['clothing']=='scrub_uniform' and
        (f['contact']=='T' or (f['handling']=='T' and f['object_belongs']=='T'))):classes.append('C')
    return classes


def outside_at(manifest,person,t):
    import graph_evidence_contract as G
    values={x['sterile'] for x in G.zone_entries(dict(ids=manifest['ids'],W=manifest['W'],context={'zone_'+p:v for p,v in manifest['context'].items()}))
            if x['person']==person and x['start_s']<=t<x['end_s']}
    return 'T' if values=={False} else 'F' if values=={True} else 'U'


def build_graph(manifest,inputs,rows,threshold=.15,policy='relaxed'):
    """Associate workspace boxes across actors/time; preserve conflicting facts."""
    zone=[];pair=[];tracks=[];items={x['id']:x for x in inputs}
    for r in sorted(rows,key=lambda r:(r['n'] if r['task']=='zone' else -1,r['id'])):
        x=items[r['id']];o=r['observation']
        if r['task']=='pair':
            for f in o['frames']:
                k=f['frame_index'];frame=x['frames'][k];a,b=frame['a_box'],frame['b_box'];h=max(1,min(a[3]-a[1],b[3]-b[1]))
                for subject,other,flag,orientation,boxkey in [(x['a'],x['b'],'a_passes_b','a_front_b_back','a_box'),(x['b'],x['a'],'b_passes_a','b_front_a_back','b_box')]:
                    points=[z[boxkey] for z in x['frames']]
                    centers=[((z[0]+z[2])/2,(z[1]+z[3])/2) for z in points]
                    motion=max(math.dist(u,v) for u in centers for v in centers)/max(1,sum(z[3]-z[1] for z in points)/len(points))
                    pair.append(dict(person=subject,target=other,n=frame['n'],t=frame['t'],near=near(box_gap(a,b)/h,f['visual_close'],threshold,policy),
                        front=f[orientation],passing=o[flag],motion=motion,citations=o['support_frame_indices'],id=r['id'],cited=min(o['support_frame_indices'])<=f['frame_index']<=max(o['support_frame_indices'])))
            continue
        if o['actor_visible']!='T':continue
        for index,target in enumerate(o['targets']):
            if not (target['box'][0]<target['box'][2] and target['box'][1]<target['box'][3]):continue
            rect=x['context_rect'];b=target['box'];global_box=[rect[0]+b[0]*(rect[2]-rect[0])/1000,rect[1]+b[1]*(rect[3]-rect[1])/1000,
                rect[0]+b[2]*(rect[2]-rect[0])/1000,rect[1]+b[3]*(rect[3]-rect[1])/1000]
            h=max(1,x['person_box'][3]-x['person_box'][1]);ratio=box_gap(x['person_box'],global_box)/h
            matches=[(iou(global_box,z['box']),j) for j,z in enumerate(tracks)]
            score,j=max(matches,default=(0,-1))
            if score<.25:
                j=len(tracks);tracks.append(dict(box=global_box,values=[]))
            tracks[j]['values'].append(target['sterile'])
            zone.append(dict(person=x['person'],target='workspace_'+str(j),n=x['n'],t=x['t'],sterile=target['sterile'] if target['kind'] in FIELDS else 'U',
                near=near(ratio,target['visual_close'],threshold,policy),gap_ratio=ratio,back=target['back_faces'],contact=target['contact'],handling=target['instrument_handling'],
                object_belongs=target['object_belongs'],clothing=o['clothing'],outside=outside_at(manifest,x['person'],x['t']),id=r['id']+':'+str(index)))
    sterility={f'workspace_{j}':('U' if len({v for v in z['values'] if v!='U'})!=1 else next(v for v in z['values'] if v!='U')) for j,z in enumerate(tracks)}
    return dict(nodes=[dict(id=p,type='person') for p in manifest['ids']]+[dict(id=k,type='workspace') for k in sterility],
                zone_edges=zone,pair_edges=pair,workspace_sterility=sterility,
                proximity=dict(kind='2D bbox gap / person height',threshold=threshold,policy=policy,calibrated=False))


def candidates(manifest,graph,arm='graph',min_support=2):
    out=[];groups={}
    for f in graph['zone_edges']:
        if arm=='flat':
            for cls in zone_classes(f):
                out.append(dict(person=f['person'],target=f['target'],**{'class':cls},start_s=f['t'],end_s=min(manifest['W'],f['t']+.2),support=[f['id']]))
            continue
        fact=dict(f)
        if arm=='graph':
            # Designation belongs to the shared workspace, not the viewing
            # actor. A known, uncontradicted value can fill an occluded view;
            # conflicting known values remain U in workspace_sterility.
            fact['sterile']=graph['workspace_sterility'][f['target']]
        lookup=groups.setdefault((f['person'],f['target']),{})
        if f['n'] in lookup:
            # Overlapping detections may associate to one workspace. Do not let
            # JSON array order choose which relation survives for that frame.
            prior=lookup[f['n']]
            for key in ['sterile','near','back','contact','handling','object_belongs','outside']:
                known={v for v in [prior[key],fact[key]] if v!='U'}
                fact[key]=next(iter(known)) if len(known)==1 else 'U'
            if prior['clothing']!=fact['clothing']:fact['clothing']='unclear'
            fact['id']=' & '.join(sorted([prior['id'],fact['id']]))
        lookup[f['n']]=fact
    for (person,target),lookup in groups.items():
        for cls in 'ABC':
            current=[]
            def emit():
                if len(current)>=(min_support if arm=='graph' else 1):
                    out.append(dict(person=person,target=target,**{'class':cls},start_s=current[0]['t'],end_s=min(manifest['W'],current[-1]['t']+.2),support=[x['id'] for x in current]))
            for f in manifest['frames']:
                row=lookup.get(f['n'])
                if row and cls in zone_classes(row):
                    current.append(row)
                else:
                    emit();current=[]
            emit()
    for f in graph['pair_edges']:
        supported=(f['near']=='T' and f['front']=='T' and f['passing']=='T')
        if arm=='graph':supported &= f['motion']>=.12 and len(set(f['citations']))>=2 and f['cited']
        if supported:
            out.append(dict(person=f['person'],target=f['target'],**{'class':'D'},start_s=f['t'],end_s=min(manifest['W'],f['t']+.2),support=[f['id']]))
    return out


def resolve(manifest,candidates,baseline):
    """No class precedence is specified in the kit. Conflicts retain the baseline."""
    import copy
    pred=copy.deepcopy(baseline);audit=[]
    for person in manifest['ids']:
        events=[x for x in candidates if x['person']==person];labels={x['class'] for x in events}
        if len(labels)!=1:
            audit.append(dict(person=person,status='abstain',reason='conflict' if labels else 'insufficient_evidence',classes=sorted(labels)));continue
        cls=next(iter(labels));best=max(events,key=lambda x:(x['end_s']-x['start_s'],len(x['support']),-x['start_s']))
        if pred.get(person,{}).get('class')=='E':
            pred[person]={k:best[k] for k in ['class','start_s','end_s']};status='corrected'
        else:status='baseline_verified' if pred.get(person,{}).get('class')==cls else 'baseline_conflict_retained'
        audit.append(dict(person=person,status=status,event=best))
    return pred,audit
