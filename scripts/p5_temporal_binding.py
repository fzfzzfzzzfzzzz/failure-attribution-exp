"""Classify scope of verbatim temporal expressions, without deciding factual truth."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run


CRITERIA={
 'target':'The quoted temporal expression is a positive time constraint on the requested final target or answer.',
 'auxiliary':'The expression is only background, a preliminary lookup, comparison material, or an explicitly rejected time constraint.',
 'unclear':'The visible request does not establish whether this expression constrains its final target.'}
INSTRUCTION=('Read only the delegated request. Identify the role of the exact quoted temporal expression. '
 'Do not judge facts, solve the task, or decide whether the request is correct. A date used to select the final person, record, event, '
 'or result is target; a date used only to gather supporting information is auxiliary. Respect negations and the full request. '
 'If the request is incomplete or the scope is not established, choose unclear.')


def request(body,span):
    if body[span['start']:span['end']]!=span['text']:raise ValueError('time quote is not verbatim')
    return dict(model='kev-4b',state='Delegated request:\n'+body+'\n\nTemporal expression to inspect:\n'+span['text'],
        questions={'binding':dict(type='choice',instructions=INSTRUCTION,criteria=CRITERIA)})


def prepare(fixture,output):
    public=read_json(fixture)
    if len(public)!=30 or any(set(r)!={'trace_id','request','span'} for r in public):raise ValueError('fixture schema/count mismatch')
    parent=read_json(ROOT/'results/p5_task_fidelity_v1/inputs/plan.json');encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for r in public:
        req=request(r['request'],r['span']);tokens=encoder.count_request(req)
        if tokens>4096:raise ValueError('over budget')
        cases.append(dict(trace_id=r['trace_id'],request=req,request_sha256=body_hash(req),input_tokens=tokens))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),budget=4096,
        cases=cases,source={n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_fixed_requests.py')},
        public_fixture_sha256=sha256_file(fixture),scope='Authored time-scope diagnostic only. No benchmark labels or task reference answers.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,labels_path,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed run mismatch')
    output.mkdir(parents=True,exist_ok=False);pending=[dict(trace_id=k,answer=r['response']['answers']['binding']) for k,r in rows.items()];write_jsonl(output/'decisions.jsonl',pending)
    labels=read_json(labels_path)
    if set(labels)!=set(rows) or Counter(r['label'] for r in labels.values())!=Counter(dict.fromkeys(CRITERIA,10)):raise ValueError('label balance mismatch')
    scored=[{**r,**labels[r['trace_id']],'correct':r['answer']['choice']==labels[r['trace_id']]['label']} for r in pending]
    per_class={c:sum(r['correct'] for r in scored if r['label']==c) for c in CRITERIA}
    false_targets=sum(r['label']!='target' and r['answer']['choice']=='target' for r in scored)
    report=dict(n=len(scored),correct=sum(r['correct'] for r in scored),per_class=per_class,false_targets=false_targets,
        development_extension_allowed=sum(r['correct'] for r in scored)>=27 and per_class['target']>=9 and false_targets<=1,
        actual_calls=len(rows),mean_call_ms=sum(r['latency_ms'] for r in rows.values())/len(rows),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),labels_sha256=sha256_file(labels_path),
        source_sha256=sha256_file(__file__),scope='Synthetic temporal binding accuracy, not failure-attribution accuracy.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--fixture',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);p.add_argument('--labels',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.fixture,a.output)
    else:score(a.plan,a.run,a.labels,a.output)
