"""Complete local request inspection using already-visible frozen candidates."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT,OUT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.eval.score import score_pair
from fa_exp.prompts.build import Encoder
from p2_common import body_hash,public_actor
from p5_pair_consistency import development_records
from p5_local_goal import extract
from p5_task_fidelity import INSTRUCTION,CRITERIA
from p5_goal_events import select
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate


REQUEST_START=re.compile(r'(?:[A-Z][A-Za-z_ -]{0,24},\s*)?(?:please\s+|search\s+for\b|find\s+(?:out\b|the\b)|look\s+up\b|identify\b|determine\b)',re.I)


def is_request(body):
    return bool(REQUEST_START.match(body.strip()))


def prepare(output):
    source=ROOT/'results/p5_local_goal_v1';parent_path=source/'inputs/plan.json';parent=read_json(parent_path);validate(parent)
    _,records=development_records();full={r['trace_id']:r for r in records}
    old_status,old_rows=sealed_run(source/'run')
    if old_status['plan_sha256']!=sha256_file(parent_path):raise ValueError('old plan mismatch')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];expanded=[]
    for r in parent['records']:
        key=r['trace_id'];state=full[key]['path_request']['state'] if full[key]['path_request'] else None
        extra=[]
        if r['route']=='review':
            for step in r['pool']:
                if step in r['eligibility']['sources']:continue
                try:task,body,audit=extract(state,step)
                except ValueError:continue
                if not is_request(body):continue
                extra.append(step)
                req=dict(model='kev-4b',state='Original task:\n'+task+'\n\nDelegated request:\n'+body,
                    questions={'fidelity':dict(type='choice',instructions=INSTRUCTION,criteria=CRITERIA)})
                tokens=encoder.count_request(req)
                if tokens>4096:raise ValueError('untruncated local request over budget')
                cases.append(dict(trace_id=key+'__'+step,parent_id=key,step_id=step,request=req,
                    request_sha256=body_hash(req),input_tokens=tokens,span_audit=audit))
        info={**r['eligibility'],'sources':sorted(r['eligibility']['sources']+extra)}
        expanded.append({**r,'eligibility':info,'added_sources':extra})
    plan={**parent,'cases':cases,'records':expanded,'source':{**parent['source'],Path(__file__).name:sha256_file(__file__)},
        'old_plan_sha256':sha256_file(parent_path),'old_prediction_sha256':old_status['prediction_sha256'],
        'scope':'Three new local calls; old identical calls reused. No candidate, evidence or path changed.'}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(new_calls=len(cases),input_tokens=sum(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('new run mismatch')
    old_root=ROOT/'results/p5_local_goal_v1';old_path=old_root/'inputs/plan.json';old_plan=read_json(old_path);old_status,old=sealed_run(old_root/'run')
    if sha256_file(old_path)!=plan['old_plan_sha256'] or old_status['prediction_sha256']!=plan['old_prediction_sha256']:raise ValueError('old run mismatch')
    previous={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_goal_events_v1/development/decisions.jsonl')}
    merged={**old,**rows};all_cases=old_plan['cases']+plan['cases'];pending=[]
    for r in plan['records']:
        key=r['trace_id'];prior=previous[key];base=r['base_answer']['choice'];symbolic=r['symbolic_choice'];info=r['eligibility']
        answers={c['step_id']:merged[c['trace_id']]['response']['answers']['fidelity'] for c in all_cases if c['parent_id']==key}
        proposed,events=select(info,answers,r['pool'])
        combined=symbolic if symbolic!=base else (proposed or base)
        if symbolic!=base and proposed and proposed!=symbolic:combined=base
        first=info['sources'][0] if info['sources'] else None
        first_choice=first if first in r['pool'] and not info['missing'] else base
        heuristic=symbolic if symbolic!=base else first_choice
        if symbolic!=base and first_choice!=base and first_choice!=symbolic:heuristic=base
        pending.append(dict(trace_id=key,selected={**prior['selected'],'expanded_goal':proposed or base,
            'expanded_combined':combined,'expanded_first_combined':heuristic},event_answers=events,proposal=proposed,
            added_sources=r['added_sources'],new_latency_ms=sum(rows[c['trace_id']]['latency_ms'] for c in plan['cases'] if c['parent_id']==key)))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev/scored_predictions.jsonl')};scored=[]
    for r,row in zip(plan['records'],pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in pending[0]['selected']}
    controls=('p3_kev','excerpt_review','minimal_diagnosis','first_dispatch_combined','expanded_first_combined')
    report=dict(metrics=metrics,heldout_allowed=all(metrics['expanded_combined']['step']>metrics[m]['step'] and metrics['expanded_combined']['joint']>=metrics[m]['joint'] for m in controls),
        runtime=dict(new_model_calls=len(rows),new_mean_ms=sum(r['new_latency_ms'] for r in pending)/len(pending),
            total_local_mean_ms=sum(r['latency_ms'] for r in merged.values())/len(pending),
            peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in merged.values()),
            scope='Total local reader time includes 28 reused and 3 new calls; symbolic construction and base inference cost are separate.'),
        source_sha256=sha256_file(__file__),plan_sha256=sha256_file(plan_path),prediction_sha256=status['prediction_sha256'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
