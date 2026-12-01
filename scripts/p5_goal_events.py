"""Aggregate operationally equivalent fidelity classes without changing raw outputs."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT,OUT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run


def select(info,answers,candidates):
    if info['missing'] or not info['sources']:return None,{}
    if set(answers)!=set(info['sources']):raise ValueError('required observation absent')
    event_answers={};changed=[];valid=True
    for node,a in answers.items():
        p=a['probabilities'];events=dict(valid=p['direct']+p['subtask'],changed=p['changed'],unclear=p['unclear'])
        order=sorted(events,key=lambda x:-events[x]);choice=order[0]
        accepted=choice!='unclear' and events[choice]>=.55 and events[order[0]]-events[order[1]]>=.15
        event_answers[node]=dict(choice=choice,probabilities=events,accepted=accepted)
        valid&=accepted
        if choice=='changed':changed.append(node)
    proposal=changed[0] if valid and len(changed)==1 and changed[0] in candidates else None
    return proposal,event_answers


def run(output):
    source=ROOT/'results/p5_local_goal_v1';path=source/'inputs/plan.json';plan=read_json(path);validate(plan);status,raw=sealed_run(source/'run')
    if status['plan_sha256']!=sha256_file(path):raise ValueError('local plan changed')
    old={r['trace_id']:r for r in read_jsonl(source/'comparison/decisions.jsonl')}
    pending=[]
    for r in plan['records']:
        key=r['trace_id'];prior=old[key];base=prior['selected']['p3_kev'];verified=prior['selected']['minimal_diagnosis']
        answers={c['step_id']:raw[c['trace_id']]['response']['answers']['fidelity'] for c in plan['cases'] if c['parent_id']==key}
        if answers!=prior['answers']:raise ValueError('cached decisions do not match sealed responses')
        proposal,event_answers=select(r['eligibility'],answers,r['pool'])
        combined=verified if verified!=base else (proposal or base)
        if verified!=base and proposal and proposal!=verified:combined=base
        selected={**prior['selected'],'event_goal':proposal or base,'event_combined':combined}
        pending.append(dict(trace_id=key,selected=selected,event_answers=event_answers,proposal=proposal))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev/scored_predictions.jsonl')};scored=[]
    for r,row in zip(plan['records'],pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in pending[0]['selected']}
    report=dict(metrics=metrics,heldout_allowed=all(metrics['event_combined']['step']>metrics[m]['step'] and metrics['event_combined']['joint']>=metrics[m]['joint'] for m in ('p3_kev','excerpt_review','minimal_diagnosis','first_dispatch_combined')),
        new_model_calls=0,source_sha256=sha256_file(__file__),parent_plan_sha256=sha256_file(path),parent_prediction_sha256=status['prediction_sha256'],
        scope='Offline operational-event aggregation of existing native probabilities. Original four-class predictions and benchmark labels unchanged.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
