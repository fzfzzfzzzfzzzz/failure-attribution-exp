"""Assess resulting requirement state instead of responsibility for the current action."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_requirement_identity import GATE,source_from_matrix

PARENT=ROOT/'results/p5_requirement_identity_v1'


def bound_request(request):
    req=deepcopy(request);state=req['state']
    _,sep,rest=state.partition('\n\nQuoted requirement to assess:\n')
    clause,sep2,_=rest.partition('\n\nImmediate preceding operation:\n')
    if not sep or not sep2 or not clause:raise ValueError('missing exact quoted requirement')
    task=state.split('\n\nQuoted requirement to assess:\n')[0].removeprefix('Original task:\n')
    if task.count(clause)!=1:raise ValueError('requirement must be unique verbatim task span')
    q=req['questions']['violation']
    q['criteria']={
        'yes':f'The observable RESULT STATE after the current operation does not satisfy this specific requirement: "{clause}".',
        'no':f'The observable RESULT STATE after the current operation satisfies this specific requirement: "{clause}". Other requirements may be violated.',
        'unclear':f'The visible observations do not establish whether the RESULT STATE after the current operation satisfies this specific requirement: "{clause}".'}
    q['instructions']=('Assess the observable RESULT STATE after the current operation, not who is responsible for causing it. A bad property retained from the preceding step still fails this requirement even when the current operation did not introduce it. A demonstrated repair can satisfy this requirement even if another requirement remains violated. Use the immediate preceding operation only to resolve explicit reuse; do not invent a missing result or transformation. Assess this exact quoted requirement alone: \"'+clause+'\".')
    return req,clause


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_requirement_binding_control.py','p5_requirement_identity.py','p5_identity_survival.py','p5_fixed_requests_wholehost.py')}


def parents():
    return [PARENT/'inputs/plan.json',PARENT/'local_presence_labels.json',PARENT/'comparison/decisions.jsonl',
            PARENT/'comparison/scored.jsonl',PARENT/'comparison/metrics.json',PARENT/'run/status.json', ROOT/'results/p5_requirement_binding_v1/comparison/decisions.jsonl',ROOT/'results/p5_requirement_binding_v1/comparison/metrics.json']


def prepare(output):
    p=read_json(PARENT/'inputs/plan.json');validate(p);sealed_run(PARENT/'run')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for c in p['cases']:
        request,clause=bound_request(c['request']);n=encoder.count_request(request)
        if n>p['budget'] or request['state']!=c['request']['state']:raise ValueError('input or budget changed')
        if list(request['questions']['violation']['criteria'])!=list(c['request']['questions']['violation']['criteria']):raise ValueError('choice order changed')
        cases.append({**c,'request':request,'request_sha256':body_hash(request),'input_tokens':n})
    output.mkdir(parents=True,exist_ok=False);(output/'inputs').mkdir()
    plan={**p,'cases':cases,'source':{**p['source'],**sources()},
          'scope':'Same I80 observations and three options/order; Keeps exact requirement binding but asks about resulting state rather than current-action responsibility. No answer or extra evidence; explicit prompt interface intervention.'}
    write_json(output/'inputs/plan.json',plan)
    write_json(output/'freeze.json',dict(source=sources(),parent_hashes={str(v.relative_to(ROOT)):sha256_file(v) for v in parents()},
        gate=GATE,primary='result_requirement_lineage',
        rule='Original local .55/.15 and unique-compatible-source rule. Original I80 presence/root gates; no new thresholds. Passing allows only a separately frozen fresh mechanism confirmation.',
        scope='Observed synthetic cases; resulting-state framing versus original action framing; manually selected public task clauses; not an automated benchmark algorithm or independent confirmation. No new finetuning.'))
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),plan_sha256=sha256_file(output/'inputs/plan.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');p=read_json(root/'inputs/plan.json');validate(p)
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('frozen source changed')
    for name,h in f['parent_hashes'].items():
        if sha256_file(ROOT/name)!=h:raise ValueError('parent changed: '+name)
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('incomplete run')
    old=list(read_jsonl(PARENT/'comparison/decisions.jsonl'));pending=[]
    bound={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_requirement_binding_v1/comparison/decisions.jsonl')}
    for r in old:
        key=r['trace_id'];matrix={q:[raw[f'{key}__{q}__s{t:04d}']['response']['answers']['violation'] for t in (1,2,3)] for q in ('c1','c2')}
        chosen,audit=source_from_matrix(matrix);ungated,_=source_from_matrix(matrix,False)
        pending.append(dict(trace_id=key,family=r['family'],matrix=matrix,audit=audit,
            choices={**r['choices'],'previous_bound_lineage':bound[key]['choices']['bound_requirement_lineage'],'result_requirement_lineage':chosen,'result_ungated_diagnostic':ungated}))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json')))
    oldscored={r['trace_id']:r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    scored=[{**r,'label':oldscored[r['trace_id']]['label'],'presence_label':oldscored[r['trace_id']]['presence_label']} for r in pending];metrics={}
    for method in pending[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][method]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
        regress=sum(r['choices']['i72_direct']==r['label'] and r['choices'][method]!=r['label'] for r in scored)
        false_unknown=sum(r['label']=='unclear' and r['choices'][method]!='unclear' for r in scored)
        metrics[method]=dict(n=32,correct=sum(per.values()),per_class=per,regressions_from_i72_direct=regress,false_certain_unknown=false_unknown,
            passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_per_class'] and regress<=GATE['regressions_from_i72_direct'] and false_unknown<=GATE['false_certain_unknown'])
    per={c:sum(r['presence_label'][q][t]==c and a['choice']==c for r in scored for q,aa in r['matrix'].items() for t,a in enumerate(aa)) for c in ('yes','no','unclear')}
    false_yes=sum(r['presence_label'][q][t]!='yes' and a['choice']=='yes' for r in scored for q,aa in r['matrix'].items() for t,a in enumerate(aa))
    passed=sum(per.values())>=GATE['presence_correct'] and all(per[c]>=v for c,v in GATE['per_class'].items()) and false_yes<=GATE['false_yes']
    report=dict(metrics=metrics,presence=dict(n=192,correct=sum(per.values()),per_class=per,false_yes=false_yes,passed=passed),
        fresh_confirmation_allowed=passed and metrics[f['primary']]['passed'],heldout_allowed=False,actual_calls=len(raw),
        mean_episode_ms=sum(r['latency_ms'] for r in raw.values())/32,
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.root,a.output)
