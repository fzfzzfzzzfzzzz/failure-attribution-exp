"""Equivalent public browser renderers; retain the frozen position rule."""
import argparse
import json
from pathlib import Path
import re
import time
from p3f_common import ROOT,OUT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_pair_consistency import development_records
from p5_local_goal import extract
from p5_observation_position import select


def rendered_observation(body):
    modern=bool(re.search(r'(?m)^The web browser is open to the page \[',body))
    legacy=bool(re.search(r'(?m)^Here is a screenshot of \[',body))
    viewport=bool(re.search(r'The viewport shows \d+%',body))
    return viewport and (modern or legacy)


def observations(state):
    if not state:return []
    text=state.partition('\n\nInferred producer-to-consumer dependencies.')[0]
    nodes=re.findall(r'(?m)^(s\d+) \| Agent [^\n]+\n',text);found=[]
    for node in nodes:
        _,body,audit=extract(state,node)
        if rendered_observation(body):found.append(dict(step_id=node,span_audit=audit,source='public modern-or-legacy browser renderer with viewport percentage'))
    return found


def inputs():
    _,dev=development_records();result={'dev':dev}
    for split,name in [('framework_holdout','holdout'),('ww_locked','ww')]:
        p=read_json(ROOT/f'results/p5_origin_validation_v1/{name}_inputs/plan.json');reqs={c['trace_id']:c['request'] for c in p['cases']}
        result[split]=[dict(trace_id=r['trace_id'],route=r['route'],pool=r['candidate_pool'],headers=r['headers'],base_answer=r['base_answer'],path_request=reqs[r['trace_id']+'__path_review']) for r in p['records']]
    p=read_json(ROOT/'results/p5_observation_protest_v1/inputs/plan.json');reqs={c['trace_id']:c['request'] for c in p['cases']}
    result['test']=[{**r,'path_request':reqs[r['review_calls']['path']] if r['review_calls'] else None} for r in p['records']]
    return result


def run(output):
    data=inputs();old_paths=dict(dev=ROOT/'results/p5_observation_position_v1/development/decisions.jsonl',
        test=ROOT/'results/p5_observation_protest_v1/comparison/decisions.jsonl',
        framework_holdout=ROOT/'results/p5_observation_transfer_v1/comparison/framework_holdout_decisions.jsonl',
        ww_locked=ROOT/'results/p5_observation_transfer_v1/comparison/ww_locked_decisions.jsonl')
    pending={};old_sources={}
    for split,records in data.items():
        old={r['trace_id']:r for r in read_jsonl(old_paths[split])};old_sources[split]=sha256_file(old_paths[split]);rr=[]
        if set(old)!={r['trace_id'] for r in records}:raise ValueError('membership differs')
        for r in records:
            start=time.perf_counter_ns();key=r['trace_id'];base=r['base_answer']['choice'];prior=old[key];state=r['path_request']['state'] if r['path_request'] else None
            found=observations(state) if r['route']=='review' else []
            position=select(base,r['pool'],found);semantic=prior['selected']['expanded_combined'];combined=semantic if semantic!=base else position
            if split in ('dev','test') and (position!=prior['selected']['first_observation'] or combined!=prior['selected']['observation_combined']):raise ValueError('format adaptation changed existing Pro choices')
            if split=='dev' and [x['step_id'] for x in found]!=[x['step_id'] for x in prior['observations']]:raise ValueError('development observation identities changed')
            if split=='test' and [x['step_id'] for x in found]!=[x['step_id'] for x in r['observations']]:raise ValueError('test observation identities changed')
            rr.append(dict(trace_id=key,selected={**prior['selected'],'format_first_observation':position,'format_combined':combined},observations=found,
                state_sha256=digest(state),added_cpu_ms=(time.perf_counter_ns()-start)/1e6))
        pending[split]=rr
    output.mkdir(parents=True,exist_ok=False)
    for split,rr in pending.items():write_jsonl(output/f'{split}_decisions.jsonl',rr)
    write_json(output/'seals.json',dict(prior_decisions=old_sources,new_decisions={s:sha256_file(output/f'{s}_decisions.jsonl') for s in pending},source_sha256=sha256_file(__file__)))
    reports={}
    for split,rr in pending.items():
        labels={r['trace_id']:r for r in read_jsonl(OUT/f'evaluation/lr2e-5_s42/{split}/scored_predictions.jsonl')};scored=[]
        for r,row in zip(data[split],rr,strict=True):
            actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
            scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
        methods=('p3_kev','expanded_combined','first_observation','observation_combined','format_first_observation','format_combined')
        metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
            replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
            harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in methods}
        reports[split]=dict(metrics=metrics,visible_observation_traces=sum(bool(r['observations']) for r in rr),mean_added_cpu_ms=sum(r['added_cpu_ms'] for r in rr)/len(rr),new_model_calls=0)
        write_jsonl(output/f'{split}_scored.jsonl',scored);write_jsonl(output/f'{split}_changed_cases.jsonl',[r for r in scored if r['selected']['format_combined']!=r['selected']['p3_kev']])
    write_json(output/'metrics.json',dict(results=reports,scope='Offline renderer adaptation of frozen evidence; previous model costs remain. Not a fresh independent test.'))
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
