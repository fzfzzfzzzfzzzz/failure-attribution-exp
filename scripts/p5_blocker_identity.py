"""Public access-error identities, carried-error support, and possible-repair veto."""
import re
from urllib.parse import urlsplit,urlunsplit
from p5_local_goal import extract
from p5_observation_formats import observations
from p5_typed_paths_v2 import page_urls,viewport


PATTERNS={
    'human_challenge':re.compile(r'(?is)\bone last step\s+please solve the challenge below to continue\b'),
    'access_denied':re.compile(r'(?im)^\s*(?:access denied|403(?: forbidden)?|forbidden)\s*$'),
    'not_found':re.compile(r'(?im)^\s*(?:404(?: not found)?|page not found)\s*$'),
}
ACK={
    'human_challenge':re.compile(r'(?i)\b(?:captcha|human verification|verification challenge|anti.bot challenge)\b'),
    'access_denied':re.compile(r'(?i)\b(?:access denied|403|forbidden|access (?:is |was )?blocked)\b'),
    'not_found':re.compile(r'(?i)\b(?:404|page not found)\b'),
}


def resource(url):
    p=urlsplit(url)
    if p.scheme.lower() not in ('http','https') or not p.hostname:return None
    # Query and path stay exact: different queries are different resources.
    return urlunsplit((p.scheme.lower(),p.netloc.lower(),p.path or '/',p.query,''))


def identify(body):
    visible=viewport(body)
    # Explicit metadata fields may survive a truncated metadata heading.
    visible=re.sub(r'(?m)^\s*["\'](?:og:|twitter:|favicon)[^\n]+$','',visible)
    findings=[]
    if len(visible)>1500:return findings
    for kind,pattern in PATTERNS.items():
        for match in pattern.finditer(visible):
            findings.append(dict(kind=kind,visible_span=list(match.span()),quote=match.group()))
    return findings


def diagnose(state,base,pool):
    result=dict(first_block=base,carried_block=base,reason='no_fixed_view',evidence=[])
    if not state:return result
    nodes=[]
    for observation in observations(state):
        step=observation['step_id'];_,body,audit=extract(state,step)
        urls=page_urls(body);address=resource(urls[0]) if len(urls)==1 else None
        nodes.append(dict(step_id=step,resource=address,findings=identify(body),
            visible_characters=len(viewport(body).strip()),span_audit=audit))
    result['evidence']=nodes
    failures=[r for r in nodes if r['findings'] and int(r['step_id'][1:])<int(base[1:])]
    if not failures:result['reason']='no_prior_explicit_block';return result
    first=failures[0]
    if first['step_id'] in pool:result['first_block']=first['step_id']
    identities={(r['resource'],f['kind']) for r in nodes if int(r['step_id'][1:])<=int(base[1:]) for f in r['findings']}
    if len(identities)!=1 or first['resource'] is None:result['reason']='ambiguous_error_identity';return result
    address,kind=next(iter(identities))
    if first['step_id'] not in pool:result['reason']='first_error_outside_fixed_pool';return result
    recovery=[r['step_id'] for r in nodes if r['resource']==address and int(first['step_id'][1:])<int(r['step_id'][1:])<=int(base[1:]) and not r['findings'] and r['visible_characters']>=20]
    if recovery:result.update(reason='possible_access_recovery',possible_recovery=recovery);return result
    try:_,base_body,_=extract(state,base)
    except ValueError:result['reason']='base_evidence_missing';return result
    base_observation=next((r for r in nodes if r['step_id']==base and r['resource']==address and any(f['kind']==kind for f in r['findings'])),None)
    match=ACK[kind].search(base_body)
    if base_observation:
        result.update(carried_block=first['step_id'],reason='same_resource_repeats_block');return result
    if not match:result['reason']='no_explicit_downstream_carry';return result
    result.update(carried_block=first['step_id'],reason='same_public_block_acknowledged',acknowledgement_span=list(match.span()),acknowledgement=match.group())
    return result
