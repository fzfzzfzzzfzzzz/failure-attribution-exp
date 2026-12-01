"""Frozen request-demand mechanism controls, without attribution-label inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate as native_validate
from p5_slots_run import validate as qwen_validate
from p5_context_pilot import sealed_run
from p5_demand_reader import request,guarded_choice,CRITERIA

ARMS=('original_pair','demand_pair','demand_context')


def prepare(output):
    author=ROOT/'research/fixtures/p5_demand_authoring_v1.json'
    families=read_json(author)
    if len(families)!=12 or any(set(r)!={'task','earlier',*CRITERIA} for r in families):raise ValueError('authored fixture schema differs')
    public=[];labels={}
    for i,r in enumerate(families):
        for j,category in enumerate(CRITERIA):
            key=f'new_{i*4+j+1:03d}'
            public.append(dict(trace_id=key,cohort='new48',task=r['task'],current=r[category],earlier=r['earlier']))
            labels[key]=category
    old=ROOT/'results/p5_task_fidelity_v1'
    parent=read_json(old/'inputs/plan.json');native_validate(parent)
    oldlabels=read_json(old/'fixtures/labels.json')
    if sha256_file(old/'fixtures/labels.json')!=read_json(old/'comparison/metrics.json')['labels_sha256']:raise ValueError('original fixture labels changed')
    for c in parent['cases']:
        prefix='Original task:\n';separator='\n\nDelegated request:\n';state=c['request']['state']
        if not state.startswith(prefix) or state.count(separator)!=1:raise ValueError('old task/request boundary differs')
        task,current=state[len(prefix):].split(separator)
        key='old_'+c['trace_id'];labels[key]=oldlabels[c['trace_id']]['label']
        public.append(dict(trace_id=key,cohort='old40',task=task,current=current,earlier='No earlier request is visible.'))
    # No expected class, answer, reason, attribution target or task solution enters a public request.
    output.mkdir(parents=True,exist_ok=False);write_json(output/'public_fixture.json',public);write_json(output/'local_labels.json',labels)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);native=[];qwen=[]
    for i,c in enumerate(public):
        for arm in ARMS[i%3:]+ARMS[:i%3]:
            req=request(c['task'],c['current'],c['earlier'],arm);n=encoder.count_request(req)
            if n>4096:raise ValueError('native mechanism request exceeds budget')
            native.append(dict(trace_id=c['trace_id']+'__'+arm,original_id=c['trace_id'],cohort=c['cohort'],arm=arm,
                request=req,request_sha256=body_hash(req),input_tokens=n))
        req=request(c['task'],c['current'],c['earlier'],'demand_context','qwen3.5-4b:direct')
        qwen.append(dict(trace_id=c['trace_id'],original_id=c['trace_id'],cohort=c['cohort'],request=req,request_sha256=body_hash(req)))
    shared={n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_demand_reader.py','p5_task_fidelity.py')}
    native_source={**shared,**{n:sha256_file(ROOT/'scripts'/n) for n in ('p5_fixed_requests.py','p5_fixed_requests_wholehost.py')}}
    np=dict(split='mechanism',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),budget=4096,
        cases=native,source=native_source,public_fixture_sha256=sha256_file(output/'public_fixture.json'))
    qp_parent=read_json(ROOT/'results/p5_slots_v1/inputs/plan.json')
    qp={k:v for k,v in qp_parent.items() if k not in ('cases','source','parent_plans','scope')}
    qp.update(cases=qwen,source={**qp_parent['source'],**shared},public_fixture_sha256=sha256_file(output/'public_fixture.json'),
        scope='I56 task-demand role diagnostic: changed classifier criterion and earlier context are explicit controls. No benchmark attribution labels or factual reference answers.')
    for directory,plan in [('native_inputs',np),('qwen_draft',qp)]:
        (output/directory).mkdir();write_json(output/directory/('plan.json' if directory=='native_inputs' else 'draft_plan.json'),plan)
    write_json(output/'local_freeze.json',dict(authoring_sha256=sha256_file(author),public_fixture_sha256=sha256_file(output/'public_fixture.json'),
        local_labels_sha256=sha256_file(output/'local_labels.json'),source=shared,
        primary='Qwen cyclic-rotation demand_context choice, vetoed to unclear when native demand_context argmax is unclear.',
        new_gate=dict(n=48,correct_minimum=44,each_class_minimum=10,false_changed_maximum=1),
        old_gate=dict(n=40,correct_minimum=36,each_class_minimum=8,false_changed_maximum=1),
        probability_policy='Keep raw scores unchanged; an abstention veto is a decision, not a synthetic probability vector.',
        scope='New authored mechanism fixture plus original compatibility control; not attribution generalization or a new algorithm claim.'))
    print(json.dumps(dict(native_calls=len(native),qwen_requests=len(qwen),max_native_tokens=max(c['input_tokens'] for c in native),
        native_plan_sha256=sha256_file(output/'native_inputs/plan.json'),qwen_draft_sha256=sha256_file(output/'qwen_draft/draft_plan.json'))))


def score(root,output):
    freeze=read_json(root/'local_freeze.json');public=read_json(root/'public_fixture.json')
    for name,h in freeze['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:raise ValueError('source changed')
    if sha256_file(root/'public_fixture.json')!=freeze['public_fixture_sha256']:raise ValueError('fixture changed')
    raw={};seals={}
    for model,validator in [('native',native_validate),('qwen',qwen_validate)]:
        path=root/f'{model}_inputs/plan.json';p=read_json(path);validator(p);status,rows=sealed_run(root/f'{model}_run')
        if status['plan_sha256']!=sha256_file(path) or list(rows)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete sealed run missing')
        raw[model]=rows;seals[model]=dict(plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'])
    pending=[]
    for c in public:
        key=c['trace_id'];a={arm:raw['native'][key+'__'+arm]['response']['answers']['fidelity'] for arm in ARMS}
        q=raw['qwen'][key]['response']['answers']['decisive_step'];choices={arm:v['choice'] for arm,v in a.items()}
        choices.update(qwen_context=q['choice'],guarded_context=guarded_choice(a['demand_context'],q))
        pending.append(dict(trace_id=key,cohort=c['cohort'],choices=choices,raw_answers={**a,'qwen_context':q},
            native_unclear_veto=a['demand_context']['choice']=='unclear'))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decisions_sha256=sha256_file(output/'decisions.jsonl'),parent_seals=seals))
    if sha256_file(root/'local_labels.json')!=freeze['local_labels_sha256']:raise ValueError('mechanism labels changed')
    labels=read_json(root/'local_labels.json');scored=[{**r,'label':labels[r['trace_id']]} for r in pending];metrics={}
    for cohort in ('new48','old40'):
        rr=[r for r in scored if r['cohort']==cohort];gate=freeze['new_gate' if cohort=='new48' else 'old_gate'];metrics[cohort]={}
        for method in pending[0]['choices']:
            per={k:sum(r['label']==k and r['choices'][method]==k for r in rr) for k in CRITERIA}
            wrong_changed=sum(r['label'] in ('direct','subtask') and r['choices'][method]=='changed' for r in rr)
            metrics[cohort][method]=dict(n=len(rr),correct=sum(per.values()),per_class=per,false_changed=wrong_changed,
                passed=sum(per.values())>=gate['correct_minimum'] and min(per.values())>=gate['each_class_minimum'] and wrong_changed<=gate['false_changed_maximum'])
    primary='guarded_context';report=dict(metrics=metrics,primary=primary,
        development_extension_allowed=all(metrics[c][primary]['passed'] for c in metrics),
        actual_native_calls=len(raw['native']),actual_qwen_calls=len(raw['qwen']),
        actual_qwen_forwards=sum(r['response']['usage']['candidate_forwards'] for r in raw['qwen'].values()),
        mean_context_native_ms=sum(raw['native'][c['trace_id']+'__demand_context']['latency_ms'] for c in public)/len(public),
        mean_qwen_ms=sum(r['latency_ms'] for r in raw['qwen'].values())/len(public),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for rows in raw.values() for r in rows.values()),
        parent_seals=seals,freeze_sha256=sha256_file(root/'local_freeze.json'),source_sha256=sha256_file(__file__),
        scope='Author-defined request-role mechanism accuracy. Original-pair control can expose criterion mismatch as well as model errors. No attribution benchmark result.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.root,a.output)
