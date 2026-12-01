"""Mechanism check: preserve the requested target versus an explicit supporting subtask."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p2_common import body_hash


CRITERIA={
 'direct':'The request directly seeks the attribute, object, and restrictions required by the original task.',
 'subtask':'The request explicitly presents a supporting intermediate query and connects its result to completing the original task.',
 'changed':'The request substitutes a different attribute, object, restriction, or output requirement as the requested deliverable, without preserving the original goal.',
 'unclear':'The request is absent or too incomplete to determine its relationship to the original task.'}
INSTRUCTION=('Assess only whether the delegated request preserves the original task goal. '
 'Do not solve the factual task or judge whether any answer is true. Different words can express the same goal. '
 'A clearly connected intermediate lookup is a legitimate subtask; asking for a different final deliverable is a goal change. '
 'Use only the displayed task and request; do not invent an unmentioned later plan.')


def sources():return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_fixed_requests.py')}


def prepare(fixture,output):
    public=read_json(fixture)
    if len(public)!=40 or any(set(r)!={'trace_id','task','request'} for r in public):raise ValueError('fixture schema/count mismatch')
    parent=read_json(ROOT/'results/p5_origin_diagnostic_v1/inputs/lr2e-5_s42_plan.json')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for r in public:
        req=dict(model='kev-4b',state='Original task:\n'+r['task']+'\n\nDelegated request:\n'+r['request'],
            questions={'fidelity':dict(type='choice',instructions=INSTRUCTION,criteria=CRITERIA)})
        tokens=encoder.count_request(req)
        if tokens>4096:raise ValueError('budget exceeded')
        cases.append(dict(trace_id=r['trace_id'],request=req,request_sha256=body_hash(req),input_tokens=tokens))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),source=sources(),
        budget=4096,cases=cases,public_fixture_sha256=sha256_file(fixture),
        scope='Synthetic semantic mechanism diagnostic. No benchmark references or labels in model input.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,labels_path,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed run mismatch')
    output.mkdir(parents=True,exist_ok=False)
    predictions=[dict(trace_id=k,answer=r['response']['answers']['fidelity']) for k,r in rows.items()]
    write_jsonl(output/'decisions.jsonl',predictions)
    labels=read_json(labels_path)
    if set(labels)!=set(rows) or Counter(r['label'] for r in labels.values())!=Counter(dict.fromkeys(CRITERIA,10)):raise ValueError('label balance differs')
    scored=[{**r,**labels[r['trace_id']],'correct':r['answer']['choice']==labels[r['trace_id']]['label']} for r in predictions]
    per_class={s:dict(n=10,correct=sum(r['correct'] for r in scored if r['label']==s)) for s in CRITERIA}
    harmful=sum(r['label'] in ('direct','subtask') and r['answer']['choice']=='changed' for r in scored)
    report=dict(n=len(scored),correct=sum(r['correct'] for r in scored),per_class=per_class,
        false_changed_on_valid=harmful,prediction_counts=dict(Counter(r['answer']['choice'] for r in scored)),
        development_extension_allowed=sum(r['correct'] for r in scored)>=36 and all(r['correct']>=8 for r in per_class.values()) and harmful<=1,
        actual_calls=len(rows),mean_call_ms=sum(r['latency_ms'] for r in rows.values())/len(rows),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),source=sources(),
        labels_sha256=sha256_file(labels_path),scope='Authored mechanism test, not independent attribution benchmark accuracy.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--fixture',type=Path)
    p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);p.add_argument('--labels',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='prepare':prepare(a.fixture,a.output)
    else:score(a.plan,a.run,a.labels,a.output)
