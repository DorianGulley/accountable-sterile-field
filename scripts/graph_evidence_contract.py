"""Compact visual-fact contract and literal C4 context edges. No model or gold-label calls."""
import copy
import hashlib
import json
from pathlib import Path
import re

VERSION = 'compact-visual-facts-v1'
MAX_FACTS = 20
DOMAINS = ('zone_identity','person_zone','proximity','orientation','contact','entry','passing')
PREDICATE_DOMAINS = dict(target_zone_is_sterile='zone_identity',person_in_unsterile_zone='person_zone',
    within_one_foot='proximity',back_faces_zone='orientation',front_faces_other_back='orientation',
    contact='contact',enters_zone='entry',passing='passing')
ZONE_PATTERN = re.compile(r'in the ([^\[\]\n]+?) \[(sterile|unsterile)\](?: \(([\d.]+)[–-]([\d.]+) s\))?')


def digest():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def zone_entries(m):
    for person in m['ids']:
        cid='zone_'+person
        for match in ZONE_PATTERN.finditer(m['context'].get(cid,'')):
            name,status,start,end=match.groups()
            yield dict(person=person,context_id=cid,target=name.strip(),sterile=status=='sterile',
                       start_s=float(start) if start is not None else 0.0,
                       end_s=float(end) if end is not None else float(m['W']))


def catalog(m):
    zones={}
    for entry in zone_entries(m):
        item=zones.setdefault(entry['target'],dict(values=set(),context_ids=set()))
        item['values'].add(entry['sterile']);item['context_ids'].add(entry['context_id'])
    return {name:dict(value=('T' if next(iter(z['values'])) else 'F') if len(z['values'])==1 else 'U',
                      context_ids=sorted(z['context_ids'])) for name,z in sorted(zones.items())}


def generation_schema(m, part):
    frames=[f['frame_id'] for f in part['frames']]
    properties=dict(person={'enum':m['ids']},target={'type':'string'},predicate={'type':'string'},
        value={'enum':['T','F','U']},start_s={'type':'number'},end_s={'type':'number'},
        frame_ids={'type':'array','minItems':1,'maxItems':2,'uniqueItems':True,'items':{'enum':frames}},
        context_ids={'type':'array','maxItems':2,'uniqueItems':True,'items':{'enum':list(m['context'])}})
    branches=[]
    for targets,predicates in [(list(catalog(m)),['within_one_foot','back_faces_zone','contact','enters_zone']),
                               (m['ids'],['within_one_foot','passing','front_faces_other_back'])]:
        if not targets:continue
        p=copy.deepcopy(properties);p['target']={'enum':targets};p['predicate']={'enum':predicates}
        branches.append(dict(type='object',additionalProperties=False,required=list(p),properties=p))
    return dict(type='object',additionalProperties=False,required=['facts'],properties=dict(
        facts=dict(type='array',minItems=1,maxItems=MAX_FACTS,items={'oneOf':branches})))


def normalize(raw, m, part):
    """Derive IDs, types, provenance labels and uncertainty; never alter reported observations."""
    facts=[]
    for i,f in enumerate(raw['facts'],1):
        f=copy.deepcopy(f)
        f.update(fact_id=f'e{i:03d}',target_type='person' if f['target'] in m['ids'] else 'zone',
                 source='mixed' if f['context_ids'] else 'visual',note='')
        facts.append(f)
    coverage={}
    frame_order=[f['frame_id'] for f in part['frames']]
    for person in m['ids']:
        own=[f for f in facts if f['person']==person]
        known={PREDICATE_DOMAINS[f['predicate']] for f in own if f['value']!='U'}
        cited={r for f in own for r in f['frame_ids']}
        refs=[r for r in frame_order if r in cited]
        # Coverage describes the pipeline assessment, never an observed behavior.
        representative=([refs[0],refs[-1]] if len(refs)>1 else refs) or frame_order[:1]
        coverage[person]=dict(checked=list(DOMAINS),unresolved=[d for d in DOMAINS if d not in known],
                              frame_ids=representative)
    audit=dict(contract=VERSION,contract_sha256=digest(),raw_sha256=hashlib.sha256(
        json.dumps(raw,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        derived_fields=['fact_id','target_type','source','note','coverage'],
        policy='Unmentioned or unknown domains remain unresolved; observations, times and citations are unchanged')
    return dict(coverage=coverage,facts=facts),audit


def context_facts(m, part, visual_facts):
    """Literal zone membership/type annotations only; never infer an event from zone changes."""
    out=[]
    def add(person,target,predicate,value,start,end,cids):
        out.append(dict(fact_id=f'ctx_{len(out)+1:03d}',person=person,target_type='zone',target=target,
                        predicate=predicate,value=value,start_s=start,end_s=end,source='context',
                        frame_ids=[],context_ids=cids,note='Literal C4 zone annotation; not a visual observation.'))
    for e in zone_entries(m):
        start,end=max(part['a'],e['start_s']),min(part['b'],e['end_s'])
        if start<=end:
            add(e['person'],e['target'],'person_in_unsterile_zone','F' if e['sterile'] else 'T',start,end,[e['context_id']])
    zones=catalog(m)
    targets={(f['person'],f['target']) for f in visual_facts if f['target_type']=='zone'}
    for person,target in sorted(targets):
        if target in zones:
            z=zones[target]
            add(person,target,'target_zone_is_sterile',z['value'],part['a'],part['b'],z['context_ids'])
    return out
