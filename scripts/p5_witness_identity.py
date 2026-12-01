"""Select public error witnesses, then trace the identity of that specific error."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p2_common import body_hash


def source_hashes():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name, 'p5_fixed_requests.py')}


def fragments(state):
    """Offsets always refer to the unchanged state; never manufacture evidence."""
    headers=list(re.finditer(r'(?m)^(s\d{4}) [^:\n]+: ', state))
    if [h[1] for h in headers] != ['s0001','s0002']:
        raise ValueError('synthetic public step boundaries differ')
    result={}
    for i,h in enumerate(headers):
        end=headers[i+1].start() if i+1<len(headers) else len(state)
        body=state[h.end():end]
        spans=[]
        for match in re.finditer(r'[^\n]+', body):
            line=match[0]
            for segment in re.finditer(r'.+?(?:[.!?](?=\s|$)|$)', line):
                raw=segment[0];text=raw.strip()
                if not text:continue
                start=h.end()+match.start()+segment.start()+len(raw)-len(raw.lstrip())
                stop=start+len(text)
                if state[start:stop]!=text:raise ValueError('span extraction differs')
                spans.append(dict(start=start,end=stop,text=text,
                                  surface='comment' if text.startswith(('#','//')) else 'observation'))
        result[h[1]]=spans
    return result


def accepted(answer):
    ps=sorted(answer['probabilities'].values(), reverse=True)
    return ps[0]>=.55 and ps[0]-ps[1]>=.15


def prepare(output):
    parent_path=ROOT/'results/p5_origin_diagnostic_v1/inputs/lr2e-5_s42_plan.json'
    parent=read_json(parent_path);validate(parent)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[];records=[]
    for c in parent['cases']:
        if '__' in c['trace_id']:continue
        state=c['request']['state'];extracted=fragments(state)
        records.append(dict(trace_id=c['trace_id'],state=state,fragments=extracted))
        for step,spans in extracted.items():
            options={f'e{i+1:02d}':f'{span["surface"]}: {span["text"]}' for i,span in enumerate(spans)}
            options['none']='No concrete error: the observable operation or result complies with the task.'
            options['unknown']='Insufficient observation to determine whether the operation or result is erroneous.'
            instruction=(f'At {step}, select the exact excerpt providing the clearest direct evidence of an operation or result '
                         'that contradicts the stated task. This is an evidence check, not a judgment of the earliest cause. '
                         'A comment is not an executed operation; if code and a comment disagree, assess the operation. '
                         'A correction of one error can coexist with a different error. Missing implementation or missing '
                         'required observations means unknown, not evidence of correctness or a fabricated error.')
            request=dict(model='kev-4b',state=state,questions={'witness':dict(type='choice',instructions=instruction,criteria=options)})
            tokens=encoder.count_request(request)
            if tokens>4096:raise ValueError('input exceeds budget')
            cases.append(dict(trace_id=c['trace_id']+'__'+step,parent_id=c['trace_id'],step_id=step,
                              request=request,request_sha256=body_hash(request),input_tokens=tokens))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),
              source=source_hashes(),budget=4096,cases=cases,records=records,parent_plan_sha256=sha256_file(parent_path),
              scope='Synthetic mechanism check only; evidence spans are exact public substrings; targets excluded.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def sealed(path,run):
    plan=read_json(path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:
        raise ValueError('sealed stage mismatch')
    return plan,status,rows


def origins(path,run,output):
    plan,status,rows=sealed(path,run)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[];records=[]
    for record in plan['records']:
        key=record['trace_id'];answers={s:rows[key+'__'+s]['response']['answers']['witness'] for s in record['fragments']}
        target=answers['s0002'];choice=target['choice']
        newrecord={**record,'witness_answers':answers,'origin_query':False}
        if choice.startswith('e'):
            quote=record['fragments']['s0002'][int(choice[1:])-1]['text']
            instruction=('Trace only the particular task-violating operation or result expressed in this exact excerpt '
                         f'from s0002: {json.dumps(quote)}. '
                         'Identify whether s0001 already explicitly contains that same error, or whether this error '
                         'first appears in s0002. Following a different upstream mistake does not count as inheriting this error. '
                         'Correcting an old error does not cancel a different newly introduced error. '
                         'Use actual operations over comments, and do not invent an upstream source.')
            request=dict(model='kev-4b',state=record['state'],questions={'source':dict(type='choice',instructions=instruction,
                criteria={'upstream':'The same specific error is already present in s0001 and is carried into s0002.',
                          'current':'This specific error first appears in s0002; s0001 may have a different error or no error.',
                          'unclear':'The observations do not establish an error with a determinate source.'})})
            tokens=encoder.count_request(request)
            if tokens>4096:raise ValueError('source input exceeds budget')
            cases.append(dict(trace_id=key,request=request,request_sha256=body_hash(request),input_tokens=tokens))
            newrecord.update(origin_query=True,selected_witness=quote)
        records.append(newrecord)
    result={**plan,'cases':cases,'records':records,'witness_plan_sha256':sha256_file(path),
            'witness_prediction_sha256':status['prediction_sha256']}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',result)
    print(json.dumps(dict(calls=len(cases),sha256=sha256_file(output/'plan.json'))))


def score(path,run,origin_path,origin_run,output):
    plan,status,rows=sealed(path,run);origins,os,oo=sealed(origin_path,origin_run)
    if origins['witness_plan_sha256']!=status['plan_sha256'] or origins['witness_prediction_sha256']!=status['prediction_sha256']:
        raise ValueError('stage dependencies differ')
    decisions=[]
    for record in origins['records']:
        ans=record['witness_answers'];one,two=ans['s0001'],ans['s0002']
        result='unclear';source=None
        if two['choice']=='none' and one['choice'].startswith('e'):
            result='corrected'
        elif two['choice'].startswith('e'):
            source=oo[record['trace_id']]['response']['answers']['source']
            result={'upstream':'propagated','current':'introduced','unclear':'unclear'}[source['choice']]
        confident=accepted(one) and accepted(two) and (source is None or accepted(source))
        decisions.append(dict(trace_id=record['trace_id'],choice=result,accepted=confident,
                              witnesses=ans,source=source,selected_witness=record.get('selected_witness')))
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'decisions.jsonl',decisions)
    # Labels are opened only after all necessary calls and deterministic decisions are sealed.
    labels=read_json(ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json')
    old=read_json(ROOT/'results/p5_origin_diagnostic_v1/ft_run/diagnostic.json')
    old_correct={r['trace_id'] for r in old['cases'] if r['correct'] is True}
    scored=[{**r,'gold':labels[r['trace_id']],'correct':r['choice']==labels[r['trace_id']]} for r in decisions]
    regressions=[r['trace_id'] for r in scored if r['trace_id'] in old_correct and not r['correct']]
    metrics=dict(n=len(scored),correct=sum(r['correct'] for r in scored),regressions=regressions,
                 accepted=sum(r['accepted'] for r in scored),actual_calls=len(rows)+len(oo),
                 development_extension_allowed=sum(r['correct'] for r in scored)>=10 and not regressions)
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',metrics)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','origins','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path)
    p.add_argument('--origin-plan',type=Path);p.add_argument('--origin-run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='origins':origins(a.plan,a.run,a.output)
    else:score(a.plan,a.run,a.origin_plan,a.origin_run,a.output)
