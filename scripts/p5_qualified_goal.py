"""Public lexical qualifiers as bounded local checks on frozen dispatch nodes."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT,OUT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash,public_actor
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_constraint_fidelity import request as constraint_request
from p5_goal_events import select


MONTHS='January February March April May June July August September October November December'.split()
PATTERNS=[('calendar',re.compile(r'\b(?:'+ '|'.join(MONTHS)+r')\s+(?:of\s+)?(?:\d{1,2},?\s+)?(?:19|20)\d{2}\b',re.I)),
 ('season',re.compile(r'\bseason\s+\d+\b',re.I)),
 ('identifier',re.compile(r'\b(?:entry(?: number)?|ID|item|record|catalogue entry|catalog entry)\s+[A-Za-z]?-?\d{2,}\b',re.I)),
 ('long_number',re.compile(r'\b\d{5,}\b')),
 ('year',re.compile(r'\b(?:19|20)\d{2}\b')),
 ('ordinal',re.compile(r'\b(?:first|second|third|fourth|fifth|last)\b',re.I)),
 ('quoted',re.compile(r'"[^"\n]{1,100}"|“[^”\n]{1,100}”'))]


def conditions(task):
    content=task.partition('\n\nProvide a concise')[0]
    spans=[]
    for kind,pattern in PATTERNS:
        for m in pattern.finditer(content):
            if any(m.start()>=s['start'] and m.end()<=s['end'] for s in spans):continue
            spans.append(dict(kind=kind,start=m.start(),end=m.end(),text=m[0]))
    return sorted(spans,key=lambda s:(s['start'],s['end'],s['kind']))


def split_local(state):
    if not state.startswith('Original task:\n'):raise ValueError('local task prefix differs')
    task,sep,body=state.removeprefix('Original task:\n').partition('\n\nDelegated request:\n')
    if not sep:raise ValueError('local request boundary absent')
    return task,body


def prepare(output):
    gate_path=ROOT/'results/p5_constraint_fidelity_v1/comparison/metrics.json'
    if not read_json(gate_path)['development_extension_allowed']:raise ValueError('constraint mechanism gate failed')
    path=ROOT/'results/p5_local_goal_v1/inputs/plan.json';parent=read_json(path);validate(parent)
    status,old=sealed_run(ROOT/'results/p5_local_goal_v1/run')
    if status['plan_sha256']!=sha256_file(path):raise ValueError('local parent seal differs')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];inventory=[]
    for c in parent['cases']:
        task,body=split_local(c['request']['state']);anchors=conditions(task)
        inventory.append(dict(parent_id=c['parent_id'],step_id=c['step_id'],conditions=anchors))
        for i,anchor in enumerate(anchors):
            if task[anchor['start']:anchor['end']]!=anchor['text']:raise ValueError('anchor span differs')
            req=constraint_request(task,anchor['text'],body);tokens=encoder.count_request(req)
            if tokens>4096:raise ValueError('input over budget')
            cases.append(dict(trace_id=c['trace_id']+f'__c{i:02d}',parent_id=c['parent_id'],step_id=c['step_id'],condition=anchor,
                request=req,request_sha256=body_hash(req),input_tokens=tokens))
    source={**parent['source'],**{n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_constraint_fidelity.py','p5_goal_events.py')}}
    plan={**parent,'cases':cases,'source':source,'condition_inventory':inventory,'parent_plan_sha256':sha256_file(path),
        'local_prediction_sha256':status['prediction_sha256'],'constraint_gate_sha256':sha256_file(gate_path)}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),total_tokens=sum(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('constraint output seal differs')
    old_status,old=sealed_run(ROOT/'results/p5_local_goal_v1/run')
    if old_status['prediction_sha256']!=plan['local_prediction_sha256']:raise ValueError('local probabilities changed')
    prior={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_goal_events_v1/development/decisions.jsonl')};pending=[]
    for r in plan['records']:
        key=r['trace_id'];base=r['base_answer']['choice'];verified=r['symbolic_choice'];info=r['eligibility']
        local={s:old[key+'__'+s]['response']['answers']['fidelity'] for s in info['sources'] if s not in info['missing']}
        _,events=select(info,local,r['pool']);audit=[];extra_ms=0
        for c in plan['cases']:
            if c['parent_id']!=key:continue
            row=rows[c['trace_id']];a=row['response']['answers']['constraint'];p=sorted(a['probabilities'].values(),reverse=True)
            conflict=a['choice']=='contradicted' and p[0]>=.55 and p[0]-p[1]>=.15
            audit.append(dict(step_id=c['step_id'],condition=c['condition'],answer=a,accepted_conflict=conflict));extra_ms+=row['latency_ms']
            if conflict:events[c['step_id']]={**events[c['step_id']],'choice':'changed','accepted':True,'qualified_conflict':True}
        changed=[s for s,a in events.items() if a['choice']=='changed']
        complete=bool(info['sources']) and not info['missing'] and set(events)==set(info['sources']) and all(a['accepted'] for a in events.values())
        proposal=changed[0] if complete and len(changed)==1 and changed[0] in r['pool'] else None
        combined=verified if verified!=base else (proposal or base)
        if verified!=base and proposal and proposal!=verified:combined=base
        pending.append(dict(trace_id=key,selected={**prior[key]['selected'],'qualified_combined':combined},proposal=proposal,events=events,
            constraint_checks=audit,extra_latency_ms=extra_ms))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev/scored_predictions.jsonl')};scored=[]
    for r,row in zip(plan['records'],pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
    methods=('p3_kev','excerpt_review','minimal_diagnosis','event_combined','first_dispatch_combined','qualified_combined')
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in methods}
    local_ms=sum(r['latency_ms'] for r in old.values())/140
    report=dict(metrics=metrics,heldout_allowed=all(metrics['qualified_combined']['step']>metrics[m]['step'] and metrics['qualified_combined']['joint']>=metrics[m]['joint'] for m in methods[:-1]),
        source=plan['source'],runtime=dict(new_constraint_calls=len(rows),reused_local_calls=len(old),mean_extra_ms=sum(r['extra_latency_ms'] for r in pending)/140,
            mean_local_plus_constraint_ms=local_ms+sum(r['extra_latency_ms'] for r in pending)/140,
            peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),scope='Includes local and condition classifier calls; original P3 and symbolic verification costs remain additional.'))
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
