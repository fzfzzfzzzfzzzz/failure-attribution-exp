"""Recover possible handoffs from exact frozen evidence, never from new raw logs."""
import re
from p5_local_goal import extract
from p5_observation_formats import rendered_observation
from p5_request_coverage import is_request


def final_value(body):
    matches=list(re.finditer(r'(?im)^\s*FINAL ANSWER:\s*([^\n]+)',body))
    if len(matches)!=1:return None
    match=matches[0];value=match[1].strip()
    if not value or '[excerpt]' in value:return None
    return dict(value=value,span=list(match.span(1)))


def closure(state,old_edges):
    if not state:return old_edges,[]
    text=state.partition('\n\nInferred producer-to-consumer dependencies.')[0]
    headers=list(re.finditer(r'(?m)^(s\d+) \| Agent ([^\n]+)\n',text))
    nodes=[]
    for h in headers:
        _,body,audit=extract(state,h[1]);nodes.append(dict(id=h[1],actor=h[2],body=body,audit=audit,header_span=list(h.span())))
    evidence=[]
    for left,right in zip(nodes,nodes[1:]):
        if int(right['id'][1:])!=int(left['id'][1:])+1:continue
        reasons=[]
        address=re.match(r'\s*'+re.escape(right['actor'])+r',\s+',left['body'],re.I)
        if address and is_request(left['body']):
            reasons.append(dict(kind='visible addressed consecutive reply',source_local_span=list(address.span()),quote=address.group()))
        if rendered_observation(left['body']) and right['actor'].casefold()=='orchestrator' and is_request(right['body']):
            reasons.append(dict(kind='visible observation followed by request',source_renderer=True,target_request_prefix=right['body'].strip()[:100]))
        a,b=final_value(left['body']),final_value(right['body'])
        if a and b and a['value']==b['value']:
            reasons.append(dict(kind='visible identical final answer',source_local_span=a['span'],target_local_span=b['span'],quote=a['value']))
        if reasons:evidence.append(dict(source=left['id'],target=right['id'],witnesses=reasons,source_span_audit=left['audit'],target_span_audit=right['audit'],target_header_span=right['header_span']))
    combined={(e['source'],e['target']):dict(e) for e in old_edges}
    for item in evidence:
        key=item['source'],item['target'];kinds=[w['kind'] for w in item['witnesses']]
        prior=combined.get(key)
        if prior:
            prior=dict(prior,accepted=True,reasons=sorted(set(prior['reasons'])|set(kinds)),closure_evidence=item)
        else:
            prior=dict(source=item['source'],target=item['target'],accepted=True,reasons=kinds,references=[],control_evidence=[],
                exact_code_reuse=False,content_reference=False,closure_evidence=item)
        prior['interpretation']='Possible information dependency derived from unchanged visible evidence; not proof of error transmission.'
        combined[key]=prior
    return [combined[k] for k in sorted(combined)],evidence
