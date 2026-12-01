"""Test metadata-free observations and executable code under frozen candidates."""

import argparse
from pathlib import Path
import re
import json

from p3f_common import ROOT, OUT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash, public_actor
from p5_context_pilot import sealed_run, clip
from p5_path_evidence_pilot import source_hashes as prior_hashes
from p5_replacement_rules import replacements
from p5_graph import HEADER, Step
from p5_raw_edges import refs
from p5_fixed_requests import validate


PRIOR=ROOT/'results/p5_path_evidence_v1'
CODE=re.compile(r'(```(?:cpp|c\+\+|c)\s*\n)(.*?)(```)',re.S)
COMMENT=re.compile(r'R"(?P<delim>[^\s()\\]{0,16})\(.*?\)(?P=delim)"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',re.S)
BOILERPLATE={'Skip to content','Accessibility Feedback','All','Search','Images','Videos','Maps','News','Copilot','More','Like','Dislike'}


def clean(text):
    text=text.split('The following metadata was extracted from the webpage:',1)[0]
    text=text.replace('Here is a screenshot of the page.','').replace('<image>','')
    text='\n'.join(line for line in text.splitlines() if line.strip() not in BOILERPLATE)
    def code(match):
        body=COMMENT.sub(lambda m: '\n' if m[0].startswith(('//','/*')) else m[0],match[2])
        return match[1]+re.sub(r'\n[ \t]*\n+', '\n',body)+match[3]
    return CODE.sub(code,text).strip()


def cleaned_request(case, old_request, encoder):
    original=old_request['state']
    chosen=set(re.findall(r'^(s\d+) \| Agent ',original,re.M))
    steps=[]
    audit=[]
    for header, raw in zip(case['headers'],case['raw_steps'],strict=True):
        if header['step_id'] not in chosen: continue
        text=clean(raw['text'])
        for call in raw['calls']:
            args=', '.join(f'{key}={value}' for key,value in sorted(call['args'].items()))
            text+=f"\nObserved tool call: {call['name']}({args})"
        actor=header['agent_id'] or 'environment'
        steps.append(Step(header['step_id'],actor,header['kind'],text))
        audit.append(dict(step_id=header['step_id'],raw_tokens=len(encoder.ids(raw['text'])),clean_tokens=len(encoder.ids(text))))
    task=original.split('\n\nObserved excerpts in execution order:',1)[0]
    path_header='Inferred producer-to-consumer dependencies.'
    path_text=original.split(path_header,1)[1].split('\n\nAdditional observed details',1)[0]
    cleaned={step.id:step.text for step in steps}
    paths=[]
    for line in path_text.splitlines():
        match=re.match(r'(s\d+) -> (s\d+): (.*)',line)
        if match:
            left,right,kinds=match.groups()
            evidence=kinds.split(', ')
            if not refs(cleaned.get(left,'')) & refs(cleaned.get(right,'')):
                evidence=[kind for kind in evidence if kind not in ('artifact reuse','observed artifact reference','artifact write read')]
            if evidence: paths.append(f"{left} -> {right}: {', '.join(evidence)}")
        else: paths.append(line)
    tail=path_header+'\n'.join(paths)
    def build(cap):
        state=[task,'Observed excerpts in execution order:']
        state.extend(f'{step.id} | Agent {step.actor}\n{clip(step.text,encoder.ids(step.text),cap,encoder)}' for step in steps)
        state.append(tail)
        return {**old_request,'state':'\n\n'.join(state)}
    low,high=1,4096
    best=None
    while low<=high:
        mid=(low+high)//2
        request=build(mid)
        if encoder.count_request(request)<=4096:
            best=(request,mid)
            low=mid+1
        else: high=mid-1
    if best is None: raise ValueError('fixed instructions do not fit')
    request,cap=best
    for row in audit:
        row.update(cap=cap,full=row['clean_tokens']<=cap)
    return request,audit


def prepare(output):
    path=PRIOR/'dev_inputs/plan.json'
    old=read_json(path)
    status,rows=sealed_run(PRIOR/'dev_run')
    if old['source']!=prior_hashes() or status['plan_sha256']!=sha256_file(path): raise ValueError('prior changed')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[]
    audit=[]
    for case in old['cases']:
        row=rows[case['trace_id']]
        request=None
        base_answer=row['response']['answers']['decisive_step']
        if row['route']=='review':
            call=row['review_calls'][row['review_call_source']['path_review']]
            request,details=cleaned_request(case,call['request'],encoder)
            audit.append(dict(trace_id=case['trace_id'],steps=details,input_tokens=encoder.count_request(request)))
        cases.append(dict(trace_id=case['trace_id'],headers=case['headers'],base_answer=base_answer,
                          candidate_pool=case['fixed_pools']['union'],route=row['route'],request=request,
                          request_sha256=body_hash(request) if request else None,input_tokens=encoder.count_request(request) if request else 0))
    source={**prior_hashes(),Path(__file__).name:sha256_file(__file__),
            'p5_fixed_requests.py':sha256_file(ROOT/'scripts/p5_fixed_requests.py'),
            'p5_replacement_rules.py':sha256_file(ROOT/'scripts/p5_replacement_rules.py')}
    plan=dict(split='dev',tag=old['tag'],checkpoint=old['checkpoint'],p3_protocol_hash=old['p3_protocol_hash'],
              source=source,budget=4096,cases=cases,inherited_prediction_sha256=status['prediction_sha256'])
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'plan.json',plan)
    write_json(output/'input_audit.json',audit)
    print(json.dumps(dict(calls=len(audit),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,output):
    plan=read_json(plan_path)
    validate(plan)
    status,rows=sealed_run(output)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]: raise ValueError('sealed output differs')
    predicted=[]
    for case in plan['cases']:
        result=rows[case['trace_id']]
        base=case['base_answer']['choice']
        selected=base
        answer=None
        if result['response']:
            answer=result['response']['answers']['decisive_step']
            selected=replacements(case['base_answer'],answer)[0]['margin_only']
        actors={h['step_id']:public_actor(h['agent_id']) for h in case['headers']}
        predicted.append(dict(trace_id=case['trace_id'],pred_step_id=selected,pred_agent_id=actors[selected],valid_output=True,
                              base_step=base,review=answer,review_latency_ms=result['latency_ms']))
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev'/'scored_predictions.jsonl')}
    scored=[dict(**r,**score_pair(r,labels[r['trace_id']]),gold_step_ids=labels[r['trace_id']]['gold_step_ids'],
                 base_correct=r['base_step'] in labels[r['trace_id']]['gold_step_ids']) for r in predicted]
    metrics=dict(n=len(scored),step=sum(r['step_correct'] for r in scored),joint=sum(r['joint_correct'] for r in scored),
                 wrong_replacements=sum(r['base_step']!=r['pred_step_id'] and not r['step_correct'] for r in scored),
                 harmed=sum(r['base_correct'] and not r['step_correct'] for r in scored),
                 rescued=sum(not r['base_correct'] and r['step_correct'] for r in scored))
    metrics['heldout_allowed']=metrics['step']>17 and metrics['joint']>=16
    write_json(output/'metrics.json',metrics)
    write_jsonl(output/'scored_predictions.jsonl',scored)
    print(json.dumps(metrics))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','score'))
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.phase=='prepare': prepare(args.output)
    else: score(args.plan,args.output)
