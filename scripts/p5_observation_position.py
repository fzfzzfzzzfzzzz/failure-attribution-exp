"""Exploratory first-visible-observation control; not a causal certificate."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT,OUT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_pair_consistency import development_records
from p5_local_goal import extract


def observation_nodes(state):
    if not state:return []
    text=state.partition('\n\nInferred producer-to-consumer dependencies.')[0]
    nodes=re.findall(r'(?m)^(s\d+) \| Agent [^\n]+\n',text);found=[]
    for node in nodes:
        _,body,audit=extract(state,node)
        if 'The web browser is open to the page [' in body and re.search(r'The viewport shows \d+%',body):
            found.append(dict(step_id=node,span_audit=audit,source='literal browser-observation renderer markers'))
    return found


def select(base,pool,observations):
    first=observations[0]['step_id'] if observations else None
    if first in pool and int(first[1:])<int(base[1:]):return first
    return base


def run(output):
    parent,records=development_records();prior_path=ROOT/'results/p5_request_coverage_v1/comparison/decisions.jsonl'
    prior={r['trace_id']:r for r in read_jsonl(prior_path)};pending=[]
    for r in records:
        key=r['trace_id'];base=r['base_answer']['choice'];old=prior[key]['selected'];state=r['path_request']['state'] if r['path_request'] else None
        observations=observation_nodes(state) if r['route']=='review' else []
        position=select(base,r['pool'],observations)
        combined=old['expanded_combined'] if old['expanded_combined']!=base else position
        pending.append(dict(trace_id=key,route=r['route'],state_sha256=digest(state),pool=r['pool'],observations=observations,
            selected={**old,'first_observation':position,'observation_combined':combined}))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/parent['tag']/'dev/scored_predictions.jsonl')};scored=[]
    for r,row in zip(records,pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
    methods=('p3_kev','excerpt_review','expanded_combined','expanded_first_combined','first_observation','observation_combined')
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in methods}
    report=dict(metrics=metrics,heldout_allowed=metrics['observation_combined']['harmed']==0 and all(metrics['observation_combined']['step']>metrics[m]['step'] and metrics['observation_combined']['joint']>=metrics[m]['joint'] for m in ('p3_kev','excerpt_review','expanded_combined','first_observation')),
        source_sha256=sha256_file(__file__),prior_decisions_sha256=sha256_file(prior_path),new_model_calls=0,
        scope='Development-informed position control, not a new causal method. First means first in the fixed visible view; I35 reader costs remain additional.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
