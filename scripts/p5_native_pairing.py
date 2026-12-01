"""Pack byte-identical states without changing any native question or criterion."""
import copy
import math
from p2_common import body_hash

ARMS=('full_single','adaptive_single','full_paired','adaptive_paired')


def pack(cases,encoder,budget):
    if not cases or any(c['request'] is None for c in cases):
        raise ValueError('only actual public requests may be packed')
    first=cases[0]['request'];questions={}
    for c in cases:
        req=c['request']
        if body_hash(req)!=c['request_sha256']:
            raise ValueError('original request changed')
        if {k:v for k,v in req.items() if k!='questions'}!={k:v for k,v in first.items() if k!='questions'}:
            raise ValueError('different state or request metadata')
        if len(req['questions'])!=1 or set(questions)&set(req['questions']):
            raise ValueError('questions must have disjoint original identifiers')
        questions.update(copy.deepcopy(req['questions']))
    request={**copy.deepcopy(first),'questions':questions};n=encoder.count_request(request)
    if n>budget:raise ValueError('packed request exceeds unchanged input budget')
    # Projecting each branch recovers the complete original request, not just its
    # options. Native question IDs are metadata, but we preserve them as well.
    for c in cases:
        qid=next(iter(c['request']['questions']))
        if body_hash({**request,'questions':{qid:questions[qid]}})!=c['request_sha256']:
            raise ValueError('branch projection differs')
    return dict(case_ids=[c['trace_id'] for c in cases],request=request,
                request_sha256=body_hash(request),input_tokens=n)


def validate_answers(request,response):
    if response.get('truncated') or set(response['answers'])!=set(request['questions']):
        raise ValueError('truncated or incomplete multi-question response')
    for qid,q in request['questions'].items():
        answer=response['answers'][qid];probs=answer.get('probabilities',{})
        if answer.get('type')!='choice' or answer.get('choice') not in q['criteria']:
            raise ValueError('invalid choice')
        if set(probs)!=set(q['criteria']) or not all(isinstance(p,(float,int)) and not isinstance(p,bool) and math.isfinite(p) and 0<=p<=1 for p in probs.values()):
            raise ValueError('invalid probability distribution')
        if abs(sum(probs.values())-1)>len(probs)*.000051+.00001:
            raise ValueError('probabilities do not sum to one')


def arm_order(index):
    # Balanced Williams design: each arm in each position and each ordered
    # adjacent pair equally often over four episodes. No inter-arm answer reuse.
    orders=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
    return tuple(ARMS[i] for i in orders[index%4])
