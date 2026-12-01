"""Isolate required-value versus generic-other interface before automatic schemas."""
import argparse
import copy
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_operation_span_parser import current_body
from p5_explicit_unobserved_guard import unobserved
from p5_literal_value_control import as_requirement
from p5_identity_survival import accepted
from p5_query_synergy_control import replay

PREVIOUS=ROOT/'results/p5_visibility_query_control_v1'
DIRECTORIES={'old':'p5_literal_value_v1','fresh':'p5_fresh_repair_stress_v2','confirm':'p5_selective_confirmation_v1'}
GATE=dict(minimum_correct={'old':30,'fresh':47,'confirm':30},maximum_parent_correct_harms=0,maximum_false_certain_unknown=0)


def generic_question(question,field):
    question=copy.deepcopy(question);other='value_b' if field['required']==0 else 'value_a'
    question['criteria'][other]='After the current operation, '+field['field']+' has an explicitly established value different from: '+field['values'][field['required']]+'.'
    return question


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_explicit_unobserved_guard.py',
        'p5_operation_span_parser.py','p5_literal_value_control.py','p5_identity_survival.py','p5_query_synergy_control.py')}


def prepare(root):
    if not read_json(PREVIOUS/'comparison/metrics.json')['actual_adaptive_execution_allowed']:raise ValueError('prior engineering gate failed')
    oldpublic={r['trace_id']:r for r in read_json(ROOT/'results/p5_identity_survival_v1/public_fixture.json')}
    oldfields=read_json(ROOT/'research/fixtures/p5_operation_fields_v1.json')
    public={g:{r['trace_id']:r for r in read_json(ROOT/'results'/d/'public_fixture.json')} for g,d in DIRECTORIES.items() if g!='old'}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];parents=[]
    for group,directory in DIRECTORIES.items():
        path=ROOT/'results'/directory/'inputs/plan.json';p=read_json(path);validate(p);parents.append(path)
        for c in p['cases']:
            if c.get('kind','value')!='value':continue
            q=int(c['requirement'][1:])-1;key=c['parent_id']
            field=oldfields[oldpublic[key]['family']][q] if group=='old' else public[group][key]['fields'][q]
            original=c['request'];req=copy.deepcopy(original)
            req['questions']['property_value']=generic_question(req['questions']['property_value'],field)
            required_key='value_a' if field['required']==0 else 'value_b'
            if req['state']!=original['state'] or req['questions']['property_value']['instructions']!=original['questions']['property_value']['instructions'] or req['questions']['property_value']['criteria'][required_key]!=original['questions']['property_value']['criteria'][required_key]:raise ValueError('required clause/state/instruction changed')
            guard=unobserved(current_body(req['state'],c['step_id']))
            n=encoder.count_request(req) if not guard else 0
            if n>p['budget']:raise ValueError('budget exceeded')
            cases.append(dict(trace_id=group+'__'+c['trace_id'],parent_id=key,group=group,requirement=c['requirement'],step_id=c['step_id'],
                required=field['required'],request=None if guard else req,request_sha256=None if guard else body_hash(req),input_tokens=n,
                paired_request_sha256=c['request_sha256'],public_visibility_guard=guard))
    if len(cases)!=864:raise ValueError('complete three-bank value matrix required')
    template=read_json(ROOT/'results/p5_selective_confirmation_v1/inputs/plan.json')
    plan={**template,'cases':cases,'source':{**template['source'],**sources()},
        'scope':'Same state bytes, field names, question instructions, criterion order and required-value literal. Only the concrete OTHER value is replaced by a generic explicitly different value. Original required-side polarity preserved. Same narrow visibility guard as I113.'}
    plan.pop('public_fixture_sha256',None)
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir();write_json(root/'inputs/plan.json',plan)
    parents += [PREVIOUS/'decisions.jsonl',PREVIOUS/'seal.json',PREVIOUS/'comparison/scored.jsonl',PREVIOUS/'comparison/metrics.json',
        ROOT/'results/p5_identity_survival_v1/public_fixture.json',ROOT/'research/fixtures/p5_operation_fields_v1.json']
    parents += [ROOT/'results'/d/'public_fixture.json' for g,d in DIRECTORIES.items() if g!='old']
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        gate=GATE,plan_sha256=sha256_file(root/'inputs/plan.json'),scope=plan['scope'],
        rule='Replace only accepted value facts in I113, reuse frozen operational ownership and original native priors, and run I112 source-then-world scheduling. No threshold fitting or schema generation in this arm.',
        gate_meaning='Preserve all previous correct cases and30/47/30 counts, with no false certainty on unknown/success. This isolates interface feasibility for an automatic task-only schema that cannot invent an unseen concrete alternative. Observed mechanisms; not independent generalization or benchmark heldout.'))
    print(json.dumps(dict(records=len(cases),actual_calls=sum(c['request'] is not None for c in cases),guarded=sum(c['request'] is None for c in cases),
        plan_sha256=sha256_file(root/'inputs/plan.json'),freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json');validate(plan)
    if f['source']!=sources() or f['gate']!=GATE or sha256_file(root/'inputs/plan.json')!=f['plan_sha256']:raise ValueError('source/gate/plan differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent differs')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=f['plan_sha256'] or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('complete value bank required')
    previous=list(read_jsonl(PREVIOUS/'decisions.jsonl'));bycase={(c['group'],c['parent_id'],c['requirement'],c['step_id']):c for c in plan['cases']};pending=[]
    for r in previous:
        group=r['group'];key=r['trace_id'];matrix=[]
        for q,row in enumerate(r['guarded_value_answers'],1):
            aa=[]
            for t in range(1,len(row)+1):
                c=bycase[(group,key,f'c{q}',f's{t:04d}')];rr=raw[c['trace_id']]['response']
                aa.append(as_requirement(rr['answers']['property_value'],c['required']) if rr else dict(choice='unclear',probabilities=dict(yes=0.,no=0.,unclear=1.)))
            matrix.append(aa)
        values=[[accepted(a) for a in row] for row in matrix]
        result=replay(values,r['ownership_answers'],r['prior']['probabilities'],'source_then_world')
        pending.append(dict(trace_id=key,group=group,previous=r['result']['choice'],matrix=matrix,values=values,result=result))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],labels_read=False))
    labels={(r['group'],r['trace_id']):r for r in read_jsonl(PREVIOUS/'comparison/scored.jsonl')}
    scored=[{**r,'label':labels[(r['group'],r['trace_id'])]['label'],'variant':labels[(r['group'],r['trace_id'])]['variant']} for r in pending];metrics={}
    for group,n in GATE['minimum_correct'].items():
        rr=[r for r in scored if r['group']==group]
        metrics[group]=dict(n=len(rr),correct=sum(r['result']['choice']==r['label'] for r in rr),
            parent_correct_harms=sum(r['previous']==r['label'] and r['result']['choice']!=r['label'] for r in rr),
            rescues=sum(r['previous']!=r['label'] and r['result']['choice']==r['label'] for r in rr),
            false_certain_unknown=sum(r['label']=='unclear' and r['result']['choice']!='unclear' for r in rr),
            mean_full_new_value_bank_ms=sum(v['latency_ms'] for k,v in raw.items() if k.startswith(group+'__'))/len(rr))
    passed=all(metrics[g]['correct']>=n and metrics[g]['parent_correct_harms']==0 and metrics[g]['false_certain_unknown']==0 for g,n in GATE['minimum_correct'].items())
    report=dict(metrics=metrics,generic_other_interface_gate_passed=passed,actual_new_calls=sum(v['response'] is not None for v in raw.values()),
        deterministic_guard_records=sum(v['response'] is None for v in raw.values()),peak_allocated_mib=max(v['response']['measurement']['peak_vram_mb'] for v in raw.values() if v['response']),
        heldout_allowed=False,cost_scope='All new value calls actually executed; operational reader and native priors reused. Whole bank latency is not adaptive end-to-end timing.',scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_jsonl(output/'failure_cases.jsonl',[r for r in scored if r['result']['choice']!=r['label']]);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
