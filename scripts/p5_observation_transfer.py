"""Transfer the frozen exploratory observation-position control without new labels."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT,OUT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash,public_actor
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_pair_consistency import development_records
from p5_goal_preservation import eligibility
from p5_goal_events import select as select_goal
from p5_local_goal import extract
from p5_request_coverage import is_request
from p5_task_fidelity import INSTRUCTION,CRITERIA
from p5_observation_position import observation_nodes,select as select_position
from p5_union_pilot import choose_review


SPLITS={'framework_holdout':'holdout','ww_locked':'ww'}


def build(records,encoder):
    cases=[];prepared=[]
    for r in records:
        r=dict(r);request=r.pop('path_request');state=request['state'] if request else None
        info=eligibility(state) if state else dict(sources=[],edges=[],missing=[])
        if r['route']=='review':
            for step in r['pool']:
                if step in info['sources']:continue
                try:task,body,audit=extract(state,step)
                except ValueError:continue
                if is_request(body):info['sources'].append(step)
        info['sources']=sorted(info['sources']);fallback=[]
        for step in info['sources']:
            if step in info['missing']:continue
            task,body,audit=extract(state,step)
            req=dict(model='kev-4b',state='Original task:\n'+task+'\n\nDelegated request:\n'+body,
                questions={'fidelity':dict(type='choice',instructions=INSTRUCTION,criteria=CRITERIA)})
            tokens=encoder.count_request(req)
            if tokens>4096:
                fallback.append(dict(step_id=step,tokens=tokens));continue
            cases.append(dict(trace_id=r['trace_id']+'__'+step,parent_id=r['trace_id'],step_id=step,request=req,
                request_sha256=body_hash(req),input_tokens=tokens,span_audit=audit))
        prepared.append({**r,'eligibility':info,'budget_fallback':fallback,'state_sha256':digest(state),
            'observations':observation_nodes(state) if r['route']=='review' else []})
    return cases,prepared


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_observation_position.py','p5_request_coverage.py',
        'p5_local_goal.py','p5_task_fidelity.py','p5_goal_events.py','p5_goal_preservation.py','p5_fixed_requests.py','p5_union_pilot.py')}


def prepare(output):
    gate_path=ROOT/'results/p5_observation_position_v1/development/metrics.json';gate=read_json(gate_path)
    if not gate['heldout_allowed'] or gate['source_sha256']!=sha256_file(ROOT/'scripts/p5_observation_position.py'):raise ValueError('development gate/source differs')
    prior_path=ROOT/'results/p5_request_coverage_v1/comparison/decisions.jsonl'
    if gate['prior_decisions_sha256']!=sha256_file(prior_path):raise ValueError('development decisions changed')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);_,dev=development_records();dc,dr=build(dev,encoder)
    expected=[]
    for directory in ('p5_local_goal_v1','p5_request_coverage_v1'):
        expected+=read_json(ROOT/'results'/directory/'inputs/plan.json')['cases']
    if {c['trace_id']:c['request_sha256'] for c in dc}!={c['trace_id']:c['request_sha256'] for c in expected}:raise ValueError('transfer reader does not reproduce actual development calls')
    scored_dev={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_observation_position_v1/development/decisions.jsonl')}
    for r in dr:
        if r['observations']!=scored_dev[r['trace_id']]['observations'] or r['pool']!=scored_dev[r['trace_id']]['pool']:raise ValueError('development position extraction changed')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'freeze.json',dict(source=sources(),development_gate_sha256=sha256_file(gate_path),
        policy='I35 proposal has priority, otherwise first visible browser observation before base and in fixed pool. Missing or overbudget local evidence keeps base.',
        scope='Exploratory position-prior transfer; not independent validation of a new causal algorithm.'))
    for split,name in SPLITS.items():
        parent_path=ROOT/f'results/p5_origin_validation_v1/{name}_inputs/plan.json';parent=read_json(parent_path);validate(parent)
        status,history=sealed_run(ROOT/f'results/p5_origin_validation_v1/{name}_review')
        if status['plan_sha256']!=sha256_file(parent_path):raise ValueError('historical review seal changed')
        symbolic_path=ROOT/f'results/p5_witness_flow_v2/heldout_transfer/{split}_decisions.jsonl'
        symbolic={r['trace_id']:r for r in read_jsonl(symbolic_path)}
        reqs={c['trace_id']:c['request'] for c in parent['cases']};records=[]
        for r in parent['records']:
            key=r['trace_id'];base=r['base_answer']['choice'];sym=symbolic[key]
            if sym['registered_task'] or sym['pred_step_id']!=base:raise ValueError('supported symbolic contract requires an actual verification stage')
            excerpt=history[key+'__excerpt_review']['response']
            records.append(dict(trace_id=key,route=r['route'],pool=r['candidate_pool'],headers=r['headers'],base_answer=r['base_answer'],
                path_request=reqs[key+'__path_review'],symbolic_choice=base,
                excerpt_choice=choose_review(base,excerpt['answers']['decisive_step']) if excerpt else base))
        cases,records=build(records,encoder)
        plan=dict(split=split,tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=parent['p3_protocol_hash'],source=sources(),budget=4096,
            cases=cases,records=records,parent_plan_sha256=sha256_file(parent_path),historical_prediction_sha256=status['prediction_sha256'],
            symbolic_fallback_sha256=sha256_file(symbolic_path),freeze_sha256=sha256_file(output/'freeze.json'))
        path=output/f'{name}_plan.json';write_json(path,plan)
        print(json.dumps(dict(split=split,calls=len(cases),budget_fallback=sum(bool(r['budget_fallback']) for r in records),sha256=sha256_file(path))))


def score(root):
    all_decisions={};plans={};model_rows={}
    for split,name in SPLITS.items():
        path=root/'inputs'/f'{name}_plan.json';plan=read_json(path);validate(plan)
        if plan['freeze_sha256']!=sha256_file(root/'inputs/freeze.json'):raise ValueError('transfer freeze changed')
        rows={}
        if plan['cases']:
            status,rows=sealed_run(root/f'{name}_run')
            if status['plan_sha256']!=sha256_file(path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('new inference seal differs')
        decisions=[]
        for r in plan['records']:
            key=r['trace_id'];base=r['base_answer']['choice'];info=r['eligibility']
            local={c['step_id']:rows[c['trace_id']]['response']['answers']['fidelity'] for c in plan['cases'] if c['parent_id']==key}
            proposal,events=(None,{}) if r['budget_fallback'] else select_goal(info,local,r['pool'])
            symbolic=r['symbolic_choice'];semantic=symbolic if symbolic!=base else (proposal or base)
            if symbolic!=base and proposal and proposal!=symbolic:semantic=base
            position=select_position(base,r['pool'],r['observations'])
            combined=semantic if semantic!=base else position
            if r['budget_fallback'] or info['missing']:combined=base
            decisions.append(dict(trace_id=key,route=r['route'],selected=dict(p3_kev=base,excerpt_review=r['excerpt_choice'],
                expanded_combined=semantic,first_observation=position,observation_combined=combined),
                events=events,proposal=proposal,observations=r['observations'],budget_fallback=r['budget_fallback'],
                added_model_ms=sum(rows[c['trace_id']]['latency_ms'] for c in plan['cases'] if c['parent_id']==key)))
        all_decisions[split]=decisions;plans[split]=plan;model_rows[split]=rows
    out=root/'comparison';out.mkdir(exist_ok=False)
    for split,rr in all_decisions.items():write_jsonl(out/f'{split}_decisions.jsonl',rr)
    write_json(out/'decision_seals.json',{s:sha256_file(out/f'{s}_decisions.jsonl') for s in all_decisions})
    reports={}
    for split,rr in all_decisions.items():
        plan=plans[split];labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/split/'scored_predictions.jsonl')};scored=[]
        for r,row in zip(plan['records'],rr,strict=True):
            actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
            scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
        metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
            replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
            harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in rr[0]['selected']}
        new=list(model_rows[split].values());reports[split]=dict(metrics=metrics,new_model_calls=len(new),
            mean_added_model_ms=sum(r['added_model_ms'] for r in rr)/len(rr),peak_allocated_mib=max((r['response']['measurement']['peak_vram_mb'] for r in new),default=None),
            scope='Frozen historical base and review predictions reused. Zero-request partitions are offline fallback outcomes, not GPU inference.')
        write_jsonl(out/f'{split}_scored.jsonl',scored)
        write_jsonl(out/f'{split}_changed_cases.jsonl',[r for r in scored if r['selected']['observation_combined']!=r['selected']['p3_kev']])
    write_json(out/'metrics.json',dict(results=reports,source=sources(),scope='Repeatedly analyzed heldouts; exploratory transfer, not a fresh lockbox.'))
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.output)
