"""Fresh confirmation of operational validity/goal-change/uncertainty decisions."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_demand_reader import request
from p5_operational_goal import event,guarded,metrics
from p5_fixed_requests import validate as nv
from p5_slots_run import validate as qv
from p5_context_pilot import sealed_run

GATES={'fresh36':dict(correct=33,per_class=dict(valid=10,changed=10,unclear=10)),
    'new48':dict(correct=44,per_class=dict(valid=20,changed=10,unclear=10)),
    'old40':dict(correct=36,per_class=dict(valid=16,changed=8,unclear=8))}


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_operational_goal.py','p5_demand_reader.py','p5_task_fidelity.py')}


def prepare(output):
    path=ROOT/'research/fixtures/p5_event_confirmation_v1.json';families=read_json(path)
    if len(families)!=12 or any(set(r)!={'task','earlier','valid','changed','unclear'} for r in families):raise ValueError('fixture schema changed')
    output.mkdir(parents=True,exist_ok=False);public=[];labels={};encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    for i,r in enumerate(families):
        for j,label in enumerate(('valid','changed','unclear')):
            key=f'event_{i*3+j+1:03d}';labels[key]=label
            public.append(dict(trace_id=key,task=r['task'],earlier=r['earlier'],current=r[label]))
    write_json(output/'public_fixture.json',public);write_json(output/'local_labels.json',labels)
    for model,template,folder in [('kev-4b','native_inputs/plan.json','native_inputs'),('qwen3.5-4b:direct','qwen_inputs/plan.json','qwen_draft')]:
        p=read_json(ROOT/'results/p5_demand_mechanism_v1'/template);cases=[]
        for c in public:
            req=request(c['task'],c['current'],c['earlier'],'demand_context',model)
            row=dict(trace_id=c['trace_id'],request=req,request_sha256=body_hash(req))
            if model=='kev-4b':
                row['input_tokens']=encoder.count_request(req)
                if row['input_tokens']>4096:raise ValueError('budget exceeded')
            cases.append(row)
        p={**p,'cases':cases,'source':{**p['source'],**sources()},'public_fixture_sha256':sha256_file(output/'public_fixture.json')}
        (output/folder).mkdir();write_json(output/folder/('plan.json' if folder=='native_inputs' else 'draft_plan.json'),p)
    write_json(output/'freeze.json',dict(source=sources(),authoring_sha256=sha256_file(path),public_sha256=sha256_file(output/'public_fixture.json'),
        local_labels_sha256=sha256_file(output/'local_labels.json'),gates=GATES,primary='guarded_operational',
        rule='Use p(valid)=p(direct)+p(subtask), p(changed), p(unclear). Native four-class unclear argmax vetoes to abstention, with no synthetic probabilities.',
        prior_decisions_sha256=sha256_file(ROOT/'results/p5_demand_mechanism_v1/comparison/decisions.jsonl'),
        prior_labels_sha256=sha256_file(ROOT/'results/p5_demand_mechanism_v1/local_labels.json'),
        scope='I56 four-class failure stays unchanged. Fresh operational mechanism confirmation, not benchmark accuracy. No new parameters or model training.'))
    print(json.dumps(dict(native_calls=36,qwen_requests=36,native_plan_sha256=sha256_file(output/'native_inputs/plan.json'))))


def score(root,output):
    f=read_json(root/'freeze.json')
    if f['source']!=sources() or f['gates']!=GATES:raise ValueError('confirmation freeze changed')
    raw={};seals={}
    for m,validate in [('native',nv),('qwen',qv)]:
        path=root/f'{m}_inputs/plan.json';p=read_json(path);validate(p);status,rows=sealed_run(root/f'{m}_run')
        if status['plan_sha256']!=sha256_file(path) or list(rows)!=[c['trace_id'] for c in p['cases']]:raise ValueError('incomplete confirmation run')
        raw[m]=rows;seals[m]=dict(plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'])
    prior=ROOT/'results/p5_demand_mechanism_v1'
    if sha256_file(prior/'comparison/decisions.jsonl')!=f['prior_decisions_sha256']:raise ValueError('prior decisions changed')
    pending=[]
    for c in read_json(root/'public_fixture.json'):
        k=c['trace_id'];n=raw['native'][k]['response']['answers']['fidelity'];q=raw['qwen'][k]['response']['answers']['decisive_step']
        pending.append(dict(trace_id=k,cohort='fresh36',native_raw=n,qwen_raw=q,answers=dict(native=event(n),qwen=event(q),guarded_operational=guarded(n,q))))
    for r in read_jsonl(prior/'comparison/decisions.jsonl'):
        n=r['raw_answers']['demand_context'];q=r['raw_answers']['qwen_context']
        pending.append(dict(trace_id=r['trace_id'],cohort=r['cohort'],native_raw=n,qwen_raw=q,answers=dict(native=event(n),qwen=event(q),guarded_operational=guarded(n,q))))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),parent_seals=seals,freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(root/'local_labels.json')!=f['local_labels_sha256'] or sha256_file(prior/'local_labels.json')!=f['prior_labels_sha256']:raise ValueError('labels changed')
    labels={**read_json(root/'local_labels.json'),**{k:'valid' if v in ('direct','subtask') else v for k,v in read_json(prior/'local_labels.json').items()}}
    result={}
    for cohort,gate in GATES.items():
        rr=[r for r in pending if r['cohort']==cohort];result[cohort]={m:metrics([r['trace_id'] for r in rr],{r['trace_id']:r['answers'][m] for r in rr},labels,gate) for m in pending[0]['answers']}
    report=dict(metrics=result,primary='guarded_operational',development_extension_allowed=all(result[c]['guarded_operational']['passed'] for c in result),
        new_native_calls=len(raw['native']),new_qwen_requests=len(raw['qwen']),new_qwen_forwards=sum(r['response']['usage']['candidate_forwards'] for r in raw['qwen'].values()),
        mean_native_ms=sum(r['latency_ms'] for r in raw['native'].values())/len(raw['native']),mean_qwen_ms=sum(r['latency_ms'] for r in raw['qwen'].values())/len(raw['qwen']),
        phase_peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for rows in raw.values() for r in rows.values()),
        source=sources(),scope='Three-action mechanism accuracy. Old four-class results unchanged; 88 old cases are reused offline, 36 fresh pairs executed. Not attribution performance.')
    write_jsonl(output/'scored.jsonl',[{**r,'label':labels[r['trace_id']]} for r in pending]);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.root,a.output)
