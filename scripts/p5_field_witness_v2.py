"""Distinguish typed URL/text from search parameters and defer the prior path read."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from p5_field_witness import goal_values, field_value, unique_events, natural_operations, relation

def classified_events(body):
    items=[]
    for e in natural_operations(body):
        if e['role']=='execute' and e['quote'].startswith('I typed '):
            # The command argument alone does not identify the destination widget.
            widget=body[e['span'][1]:].split('\n',1)[0][:160]
            is_search=bool(re.search(r'\b(?:search|address bar)\b',widget,re.I))
            field='URL input' if re.match(r'https?://',e['value'],re.I) else ('search query' if is_search else 'text input')
            if e['field']=='search query':
                e={**e,'field':field,'widget_text':widget}
            elif not is_search or re.search(r"I typed ['\"‘“]https?://",e['quote'],re.I):
                continue
        items.append(e)
    return unique_events(items)

def infer(row,load_proposal):
    decision=dict(selected=row['strict'],events={},links=[],candidate_evidence=[],path_reads=0,reason='outside_review')
    if row['route']!='review':
        return decision
    events={s:classified_events(body) for s,body in row['bodies'].items()}
    targets=goal_values(row['task'])
    supported=set()
    decision.update(events=events,targets=targets,reason='insufficient_evidence')
    for a,b in row['edges']:
        for field in sorted(events.get(a,{}).keys() & events.get(b,{}).keys()):
            x,y=events[a][field],events[b][field]
            target=targets.get(field)
            op=relation(x,y,target)
            decision['links'].append(dict(source=a,dest=b,field=field,relation=op,prior=x,current=y,target=target))
            if not target or y['role']!='execute' or field_value(field,y['value'])==field_value(field,target):
                continue
            if field=='as-of date' and len(y['value'].split())!=len(target.split()):
                continue
            parents={s for s,d in row['edges'] if d==b and field in events.get(s,{})}
            later_correct=any(s>b and field in es and field_value(field,es[field]['value'])==field_value(field,target)
                              for s,es in events.items())
            if len(parents)==1 and not later_correct and op in ('overwrite','executed_as_requested'):
                supported.add(b if op=='overwrite' else a)
    decision['candidate_evidence']=sorted(supported)
    if len(supported)==1:
        origin=next(iter(supported))
        if origin!=row['base'] and origin in row['pool']:
            proposal=load_proposal(row['trace_id'])
            decision['path_reads']=1
            if origin==proposal:
                decision.update(selected=origin,reason='corroborated_field_origin')
    return decision

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('expected_sha');p.add_argument('output',type=Path)
    args=p.parse_args()
    raw=args.input.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=args.expected_sha:raise ValueError('frozen plan differs')
    loaded=json.loads(raw);bank=loaded['path_proposals']
    rows=[]
    for row in loaded['records']:
        if 'proposal' in row:raise ValueError('reader received an eager path proposal')
        start=time.perf_counter_ns()
        result=infer(row,bank.__getitem__)
        elapsed=(time.perf_counter_ns()-start)/1e6
        rows.append(dict(trace_id=row['trace_id'],route=row['route'],cpu_wall_ms=elapsed,**result))
    with args.output.open('x',encoding='utf8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
