"""Fresh falsification audit of frozen readers and repair inference, not promotion."""
import argparse
import copy
import json
import random
import time
from pathlib import Path
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_identity_survival import accepted
from p5_literal_value_control import as_requirement
from p5_requirement_identity import source_from_matrix
from p5_repair_frontier_control import infer
from p5_repair_prior_projection import select

AUTHOR=ROOT/'research/fixtures/p5_fresh_repair_stress_v1.json'
LITERAL=ROOT/'results/p5_literal_value_v1'
IDENTITY=ROOT/'results/p5_identity_survival_v1'
VARIANTS=('old','new','recur','unknown','independent','no_failure')
PRIMARY='feasible_prior_projection'


def operations(variant):
    second=(0,0) if variant=='recur' else (None,1)
    last={'old':(None,0),'new':(0,None),'recur':(1,None),
          'independent':(1,0),'no_failure':(0,0)}.get(variant)
    return [(1,0),second,last]


def run_symbolic(ops,repair=None):
    current=[0,0];history=[]
    for t,op in enumerate(ops):
        if op is None:return history+[None]
        current=[old if new is None else new for old,new in zip(current,op,strict=True)]
        if repair==t:current=[0,0]
        history.append(list(current))
    return history


def authored_labels(variant):
    ops=operations(variant);history=run_symbolic(ops)
    source='unclear'
    if history[-1] is not None and any(history[-1]):
        source=next(f's{i+1:04d}' for i in range(3) if not any(run_symbolic(ops,i)[-1]))
    presence={f'c{q+1}':['unclear' if row is None else 'yes' if row[q] else 'no' for row in history] for q in range(2)}
    return dict(source=source,presence=presence,declared_operations=ops,history=history)


def literal_question(field):
    return dict(type='choice',instructions='Identify the resulting CURRENT value of this one property: '+field['field']+'. '
        'Read the actual operations; use the immediate predecessor only to resolve explicit reuse. '
        'Report the value even if it violates the task. Do not decide who caused it or whether it is correct. '
        'Retaining a value still leaves that value in the current result. Do not invent a missing transformation or output.',
        criteria=dict(value_a='After the current operation, '+field['field']+' is: '+field['values'][0]+'.',
            value_b='After the current operation, '+field['field']+' is: '+field['values'][1]+'.',
            unknown='The visible observations do not establish the current value of '+field['field']+'.'))


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_literal_value_control.py',
        'p5_identity_survival.py','p5_requirement_identity.py','p5_repair_frontier_control.py',
        'p5_repair_prior_projection.py','p5_fixed_requests_wholehost.py')}


def prepare(root):
    template=read_json(LITERAL/'inputs/plan.json');validate(template)
    oldfield=read_json(ROOT/'research/fixtures/p5_operation_fields_v1.json')['two_key_order'][0]
    if literal_question(oldfield)!=template['cases'][0]['request']['questions']['property_value']:
        raise ValueError('literal question changed from I97')
    rootq=next(c['request']['questions']['source'] for c in read_json(IDENTITY/'inputs/plan.json')['cases'] if c['kind']=='root')
    families=read_json(AUTHOR)
    if len(families)!=8:raise ValueError('eight authored combinations required')
    population=[(family,v) for family in families for v in VARIANTS]
    random.Random(202611141725).shuffle(population)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];public=[];labels={}
    for i,(row,variant) in enumerate(population,1):
        key=f'stress_{i:03d}'
        second=row['restored'] if variant=='recur' else row['both']
        last=('I ran an external transformation on the preceding result. Its implementation and its output are not included in this log.'
              if variant=='unknown' else row['restored'] if variant=='no_failure' else row[variant])
        bodies=[row['first'],second,last]
        state='Task:\n'+row['task']+'\n\nObserved trajectory:\ns0001 Producer: '+bodies[0]+'\ns0002 Transformer: '+bodies[1]+'\ns0003 Finalizer: '+bodies[2]+'\n\nObserved handoffs: s0001 -> s0002 -> s0003.'
        public.append(dict(trace_id=key,family=row['family'],state=state,fields=row['fields'],clauses=row['clauses']))
        labels[key]={**authored_labels(variant),'variant':variant}
        local_cases=[]
        req=dict(model='kev-4b',state=state,questions={'source':copy.deepcopy(rootq)})
        local_cases.append(dict(trace_id=key+'__root',parent_id=key,kind='root',request=req))
        for q,(clause,field) in enumerate(zip(row['clauses'],row['fields'],strict=True),1):
            if row['task'].count(clause)!=1 or field['required'] not in (0,1):raise ValueError('manual public schema invalid')
            for t,current in enumerate(bodies,1):
                previous=bodies[t-2] if t>1 else '[No preceding operation.]'
                local='Original task:\n'+row['task']+'\n\nQuoted requirement to assess:\n'+clause+'\n\nImmediate preceding operation:\n'+previous+'\n\nCurrent operation at '+f's{t:04d}'+':\n'+current
                req=dict(model='kev-4b',state=local,questions={'property_value':literal_question(field)})
                local_cases.append(dict(trace_id=f'{key}__c{q}__s{t:04d}',parent_id=key,kind='value',
                    requirement=f'c{q}',step_id=f's{t:04d}',request=req))
        if i%2==0:local_cases=local_cases[1:]+local_cases[:1]
        for c in local_cases:
            c.update(request_sha256=body_hash(c['request']),input_tokens=encoder.count_request(c['request']))
            if c['input_tokens']>template['budget']:raise ValueError('unchanged budget exceeded')
        cases.extend(local_cases)
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    write_json(root/'public_fixture.json',public);write_json(root/'local_labels.json',labels)
    plan={**template,'cases':cases,'source':{**template['source'],**sources()},
        'public_fixture_sha256':sha256_file(root/'public_fixture.json'),
        'scope':'Fresh authored combinations; frozen I72 root question and I97 literal question. Same 4096 cap. Manual public schema, two-bit simulator only. No benchmark or original-gate promotion.'}
    write_json(root/'inputs/plan.json',plan)
    parents=[AUTHOR,LITERAL/'inputs/plan.json',IDENTITY/'inputs/plan.json',ROOT/'results/p5_repair_frontier_v1/freeze.json',ROOT/'results/p5_repair_prior_projection_v1/freeze.json']
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        public_sha256=sha256_file(root/'public_fixture.json'),labels_sha256=sha256_file(root/'local_labels.json'),primary=PRIMARY,
        unchanged_methods=['native_direct','literal_value_lineage','repair_persistent',PRIMARY,'relaxed_prior_projection'],
        purpose='Independent falsification/stress audit, not promotion of failed I97/I100/I101 or a benchmark heldout. No threshold or prompt fitting on these outcomes.',
        preregistered_analysis='Report all48 and original-regime32 separately; independently overwritten same values and successful no-failure controls form16 stress cases. Count all correctness, regressions from native/literal/repair, false certainty for unknown and no-failure, state readouts, measured latency and VRAM. No result here alone authorizes benchmark heldout.',
        limitation='New combinations overlap familiar primitive operations, not strong out-of-domain evidence. Manual task schema is not an automatic extractor. Authored symbolic intervention labels are not real-agent replay. Explicit reset cases deliberately falsify the persistent-copy assumption; preserve that result rather than redefining labels.'))
    print(json.dumps(dict(calls=len(cases),traces=len(public),max_tokens=max(c['input_tokens'] for c in cases),plan_sha256=sha256_file(root/'inputs/plan.json'),freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json');validate(plan)
    if f['source']!=sources():raise ValueError('frozen source changed')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed: '+p)
    if sha256_file(root/'public_fixture.json')!=f['public_sha256']:raise ValueError('public fixture changed')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed complete run required')
    pending=[]
    for row in read_json(root/'public_fixture.json'):
        key=row['trace_id'];native=raw[key+'__root']['response']['answers']['source'];matrix={};start=time.perf_counter_ns()
        for q,field in enumerate(row['fields'],1):
            matrix[f'c{q}']=[as_requirement(raw[f'{key}__c{q}__s{t:04d}']['response']['answers']['property_value'],field['required']) for t in (1,2,3)]
        literal,_=source_from_matrix(matrix);states=[[accepted(a) for a in matrix[q]] for q in ('c1','c2')]
        repair,audit=infer(states);relaxed,raudit=infer(states,True)
        choices=dict(native_direct=native['choice'],literal_value_lineage=literal,repair_persistent=repair,
            feasible_prior_projection=select(audit['possible_earliest_repairs'],native['probabilities']),
            relaxed_prior_projection=select(raudit['possible_earliest_repairs'],native['probabilities']))
        pending.append(dict(trace_id=key,family=row['family'],matrix=matrix,states=states,prior=native,choices=choices,
            repair_audit=audit,relaxed_audit=raudit,program_inference_ms=(time.perf_counter_ns()-start)/1e6))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],authored_labels_read=False))
    if sha256_file(root/'local_labels.json')!=f['labels_sha256']:raise ValueError('labels changed')
    labels=read_json(root/'local_labels.json');scored=[{**r,'label':labels[r['trace_id']]} for r in pending];metrics={}
    groups={'all48':scored,'original_regime32':[r for r in scored if r['label']['variant'] in VARIANTS[:4]],
            'reset_success_stress16':[r for r in scored if r['label']['variant'] in VARIANTS[4:]]}
    for group,rows in groups.items():
        metrics[group]={}
        for name in f['unchanged_methods']:
            metrics[group][name]=dict(n=len(rows),correct=sum(r['choices'][name]==r['label']['source'] for r in rows),
                by_variant={v:sum(r['label']['variant']==v and r['choices'][name]==r['label']['source'] for r in rows) for v in VARIANTS},
                regressions={b:sum(r['choices'][b]==r['label']['source'] and r['choices'][name]!=r['label']['source'] for r in rows) for b in ('native_direct','literal_value_lineage','repair_persistent')},
                false_certain_unknown=sum(r['label']['variant']=='unknown' and r['choices'][name]!='unclear' for r in rows),
                false_certain_no_failure=sum(r['label']['variant']=='no_failure' and r['choices'][name]!='unclear' for r in rows))
    presence={c:dict(n=sum(r['label']['presence'][q][t]==c for r in scored for q in ('c1','c2') for t in range(3)),
        correct=sum(r['label']['presence'][q][t]==c and a['choice']==c for r in scored for q,aa in r['matrix'].items() for t,a in enumerate(aa))) for c in ('yes','no','unclear')}
    rootcost=sum(r['latency_ms'] for k,r in raw.items() if k.endswith('__root'))/48
    valuecost=sum(r['latency_ms'] for k,r in raw.items() if not k.endswith('__root'))/48
    result=dict(primary=PRIMARY,metrics=metrics,presence=presence,actual_calls=len(raw),mean_root_call_ms=rootcost,
        mean_six_value_calls_ms=valuecost,mean_combined_measured_ms=rootcost+valuecost,
        mean_program_inference_ms=sum(r['program_inference_ms'] for r in pending)/48,
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),
        benchmark_promotion_allowed=False,prior_failed_gates_unchanged=True,purpose=f['purpose'],limitation=f['limitation'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)

