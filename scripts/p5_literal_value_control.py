"""Read concrete current property values; compare with task requirements in code."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_requirement_identity import GATE, source_from_matrix

PARENT=ROOT/'results/p5_requirement_identity_v1'
BOUND=ROOT/'results/p5_requirement_binding_v1'
IDENTITY=ROOT/'results/p5_identity_survival_v1'
FIELDS=ROOT/'research/fixtures/p5_operation_fields_v1.json'
PRIMARY='literal_value_lineage'


def as_requirement(answer,required):
    mapping={'value_a':'no' if required==0 else 'yes',
             'value_b':'no' if required==1 else 'yes','unknown':'unclear'}
    if set(answer['probabilities'])!=set(mapping):raise ValueError('value schema mismatch')
    return dict(choice=mapping[answer['choice']],probabilities={mapping[k]:v for k,v in answer['probabilities'].items()})


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_requirement_identity.py',
        'p5_identity_survival.py','p5_fixed_requests_wholehost.py')}


def prepare(root):
    old=read_json(PARENT/'inputs/plan.json');validate(old)
    public={r['trace_id']:r for r in read_json(IDENTITY/'public_fixture.json')}
    fields=read_json(FIELDS);encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];records=[]
    for c in old['cases']:
        field=fields[public[c['parent_id']]['family']][int(c['requirement'][1:])-1]
        req=dict(model='kev-4b',state=c['request']['state'],questions={'property_value':dict(type='choice',
            instructions='Identify the resulting CURRENT value of this one property: '+field['field']+'. '
                'Read the actual operations; use the immediate predecessor only to resolve explicit reuse. '
                'Report the value even if it violates the task. Do not decide who caused it or whether it is correct. '
                'Retaining a value still leaves that value in the current result. Do not invent a missing transformation or output.',
            criteria=dict(value_a='After the current operation, '+field['field']+' is: '+field['values'][0]+'.',
                value_b='After the current operation, '+field['field']+' is: '+field['values'][1]+'.',
                unknown='The visible observations do not establish the current value of '+field['field']+'.'))})
        n=encoder.count_request(req)
        if req['state']!=c['request']['state'] or n>old['budget']:raise ValueError('state or input budget changed')
        cases.append({**c,'request':req,'request_sha256':body_hash(req),'input_tokens':n})
        records.append(dict(trace_id=c['trace_id'],parent_id=c['parent_id'],requirement=c['requirement'],required=field['required']))
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    plan={**old,'cases':cases,'source':{**old['source'],**sources()},
        'scope':'Exact I80 local state bytes; change only question and three concrete value descriptions. Manual public property/value mapping from I96. No benchmark answers or new observations.'}
    write_json(root/'inputs/plan.json',plan);write_json(root/'public_mapping.json',records)
    parents=[PARENT/'inputs/plan.json',PARENT/'local_presence_labels.json',PARENT/'comparison/decisions.jsonl',
        BOUND/'comparison/decisions.jsonl',IDENTITY/'local_labels.json',IDENTITY/'public_fixture.json',FIELDS]
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        mapping_sha256=sha256_file(root/'public_mapping.json'),primary=PRIMARY,gate=GATE,
        rule='Translate concrete property value to requirement yes/no/unclear using the public authored task schema, then apply the original I80 .55/.15 and all-compatible-state source inference. No new thresholds.',
        scope=plan['scope'],limitation='Manual public task semantics, observed mechanisms, and state-run episode abstraction; independent same-value introductions are not identified. Interface/component diagnosis, not a new graph algorithm. Fresh confirmation only if both original I80 presence and root gates pass.'))
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),plan_sha256=sha256_file(root/'inputs/plan.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');p=read_json(root/'inputs/plan.json');validate(p)
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('frozen source or gate changed')
    for name,value in f['parents'].items():
        if sha256_file(ROOT/name)!=value:raise ValueError('parent changed: '+name)
    if sha256_file(root/'public_mapping.json')!=f['mapping_sha256']:raise ValueError('task value mapping changed')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete sealed run required')
    mapping={r['trace_id']:r for r in read_json(root/'public_mapping.json')}
    old={r['trace_id']:r for r in read_jsonl(PARENT/'comparison/decisions.jsonl')}
    bound={r['trace_id']:r for r in read_jsonl(BOUND/'comparison/decisions.jsonl')};pending=[]
    for r in read_json(IDENTITY/'public_fixture.json'):
        key=r['trace_id'];values={q:[raw[f'{key}__{q}__s{t:04d}']['response']['answers']['property_value'] for t in (1,2,3)] for q in ('c1','c2')}
        matrix={q:[as_requirement(a,mapping[f'{key}__{q}__s{t:04d}']['required']) for t,a in enumerate(aa,1)] for q,aa in values.items()}
        choice,audit=source_from_matrix(matrix);ungated,_=source_from_matrix(matrix,False)
        pending.append(dict(trace_id=key,family=r['family'],values=values,matrix=matrix,audit=audit,
            choices=dict(native_direct=old[key]['choices']['i72_direct'],requirement_lineage=old[key]['choices']['requirement_lineage'],
                bound_requirement=bound[key]['choices']['bound_requirement_lineage'],literal_value_lineage=choice,ungated_diagnostic=ungated)))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],authored_labels_read=False))
    labels=read_json(PARENT/'local_presence_labels.json');roots=read_json(IDENTITY/'local_labels.json')
    scored=[{**r,'presence_labels':labels[r['trace_id']],'label':roots[r['trace_id']]['source']} for r in pending];metrics={}
    for method in pending[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][method]==c for r in scored) for c in ('s0001','s0002','s0003','unclear')}
        regress=sum(r['choices']['native_direct']==r['label'] and r['choices'][method]!=r['label'] for r in scored)
        false=sum(r['label']=='unclear' and r['choices'][method]!='unclear' for r in scored)
        metrics[method]=dict(n=32,correct=sum(per.values()),per_class=per,native_regressions=regress,false_certain_unknown=false,
            passed=sum(per.values())>=GATE['root_correct'] and min(per.values())>=GATE['root_per_class'] and regress<=GATE['regressions_from_i72_direct'] and false<=GATE['false_certain_unknown'])
    per={c:sum(r['presence_labels'][q][t]==c and a['choice']==c for r in scored for q,aa in r['matrix'].items() for t,a in enumerate(aa)) for c in ('yes','no','unclear')}
    false=sum(r['presence_labels'][q][t]!='yes' and a['choice']=='yes' for r in scored for q,aa in r['matrix'].items() for t,a in enumerate(aa))
    presence_pass=sum(per.values())>=GATE['presence_correct'] and all(per[c]>=v for c,v in GATE['per_class'].items()) and false<=GATE['false_yes']
    report=dict(primary=PRIMARY,metrics=metrics,presence=dict(n=192,correct=sum(per.values()),per_class=per,false_yes=false,passed=presence_pass),
        fresh_confirmation_allowed=presence_pass and metrics[PRIMARY]['passed'],heldout_allowed=False,actual_calls=len(raw),
        mean_episode_ms=sum(r['latency_ms'] for r in raw.values())/32,peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'],limitation=f['limitation'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
