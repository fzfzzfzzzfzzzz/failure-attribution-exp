"""Local semantic conflict with one explicit, quoted public task condition."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p2_common import body_hash


CRITERIA={
 'preserved':'The request explicitly retains this task condition or a semantically equivalent condition.',
 'contradicted':'The requested operation or deliverable explicitly conflicts with this task condition; it requires something incompatible.',
 'unspecified':'The request does not establish either preservation or contradiction of this condition, including a preliminary lookup that omits it.'}
INSTRUCTION=('Compare the delegated request with only the quoted condition, interpreted in the original task. '
 'Do not solve the task or judge external factual claims. Different wording can preserve the same condition. '
 'Omission, a preliminary lookup, and missing information are not contradictions. '
 'Choose contradicted only for an explicit incompatible requirement, not because a request is less detailed.')


def request(task,condition,delegation):
    if condition not in task:raise ValueError('condition is not an exact task substring')
    return dict(model='kev-4b',state='Original task:\n'+task+'\n\nCondition to check (quoted from the task):\n'+condition+'\n\nDelegated request:\n'+delegation,
        questions={'constraint':dict(type='choice',instructions=INSTRUCTION,criteria=CRITERIA)})


def sources():return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_fixed_requests.py')}


def prepare(fixture,output):
    public=read_json(fixture)
    if len(public)!=30 or any(set(r)!={'trace_id','task','condition','request'} for r in public):raise ValueError('public fixture schema/count differs')
    parent=read_json(ROOT/'results/p5_task_fidelity_v1/inputs/plan.json')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for r in public:
        req=request(r['task'],r['condition'],r['request']);tokens=encoder.count_request(req)
        if tokens>4096:raise ValueError('budget exceeded')
        cases.append(dict(trace_id=r['trace_id'],request=req,request_sha256=body_hash(req),input_tokens=tokens))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),source=sources(),budget=4096,cases=cases,
        public_fixture_sha256=sha256_file(fixture),scope='Authored local constraint diagnostic. No benchmark answers in inputs.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,labels_path,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed run differs')
    pending=[dict(trace_id=k,answer=r['response']['answers']['constraint']) for k,r in rows.items()]
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels=read_json(labels_path)
    if set(labels)!=set(rows) or Counter(r['label'] for r in labels.values())!=Counter(dict.fromkeys(CRITERIA,10)):raise ValueError('label balance differs')
    scored=[{**r,**labels[r['trace_id']],'correct':r['answer']['choice']==labels[r['trace_id']]['label']} for r in pending]
    per_class={c:sum(r['correct'] for r in scored if r['label']==c) for c in CRITERIA}
    false_conflicts=sum(r['label']!='contradicted' and r['answer']['choice']=='contradicted' for r in scored)
    report=dict(n=len(scored),correct=sum(r['correct'] for r in scored),per_class=per_class,false_conflicts=false_conflicts,
        development_extension_allowed=sum(r['correct'] for r in scored)>=27 and per_class['contradicted']>=9 and false_conflicts<=1,
        actual_calls=len(rows),mean_call_ms=sum(r['latency_ms'] for r in rows.values())/len(rows),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),source=sources(),labels_sha256=sha256_file(labels_path),
        scope='Three-class synthetic constraint diagnostic; not four-class fidelity accuracy or benchmark attribution accuracy.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--fixture',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);p.add_argument('--labels',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='prepare':prepare(a.fixture,a.output)
    else:score(a.plan,a.run,a.labels,a.output)
