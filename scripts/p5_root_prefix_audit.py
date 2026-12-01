"""Describe saved root-readout trajectories; never select a new reasoning budget."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_prefix_run import validate
from p5_root_prefix_control import choose
from p5_transport_calibrate import evaluate

PARENT=ROOT/'results/p5_root_prefix_control_v1'
BUDGETS=(0,128,512,1024)


def run(output):
    path=PARENT/'inputs/plan.json';plan=read_json(path);validate(plan)
    status,raw=sealed_run(PARENT/'run')
    if status['plan_sha256']!=sha256_file(path):raise ValueError('parent root run changed')
    pending=[]
    for row in plan['records']:
        key=row['trace_id'];base=row['base_answer']['choice'];choices={'p3_kev':base};details={}
        response=raw.get(key+'__think',{}).get('response')
        for budget in BUDGETS:
            readout=response.get('readouts',{}).get(str(budget)) if response else None
            answer=readout['answer'] if readout else None
            choices[f'raw_{budget}']=answer['choice'] if answer else base
            choices[f'gated_{budget}']=choose(answer,base)
            details[str(budget)]=dict(answer=answer,ending=readout['ending'],
                observed_generation_plus_readout_ms=readout['generation_to_checkpoint_ms']+readout['readout_ms']) if readout else None
        pending.append(dict(trace_id=key,route=row['route'],selected=choices,prefixes=details))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(source_sha256=sha256_file(__file__),decisions_sha256=sha256_file(output/'decisions.jsonl'),
        plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'],budgets=list(BUDGETS),
        policy='Descriptive only. The primary budget remains 1024; do not promote the best retrospective prefix.'))
    from prepare_p3_pilot import selected_labels
    labels=selected_labels({r['trace_id'] for r in plan['records']});metrics={};scored=[];by_method={}
    for method in pending[0]['selected']:
        metrics[method],ss=evaluate(plan['records'],{r['trace_id']:r['selected'][method] for r in pending},labels)
        by_method[method]={r['trace_id']:r for r in ss};scored.extend({**r,'method':method} for r in ss)
    previous=read_json(PARENT/'comparison/metrics.json')['metrics']['think_gated']
    if metrics['gated_1024']!=previous:raise ValueError('main 1024 decision audit differs')
    changes={}
    for a,b in zip(BUDGETS,BUDGETS[1:]):
        first=by_method[f'gated_{a}'];second=by_method[f'gated_{b}']
        changes[f'{a}->{b}']=dict(
            decision_changes=sum(first[k]['selected']!=second[k]['selected'] for k in first),
            correct_to_wrong=sum(first[k]['step_correct'] and not second[k]['step_correct'] for k in first),
            wrong_to_correct=sum(not first[k]['step_correct'] and second[k]['step_correct'] for k in first))
    key_cases=[r for r in pending if r['trace_id'] in {
        'livecodebench_pro_metagpt_0028','simpleqa_verified_magentic-one_0048','simpleqa_verified_magentic-one_0458',
        'livecodebench_pro_metagpt_0040','bigcodebench_metagpt_0016'}]
    result=dict(metrics=metrics,gated_transitions=changes,
        measured_partial_costs={str(b):sum(r['prefixes'][str(b)]['observed_generation_plus_readout_ms'] for r in pending if r['prefixes'][str(b)])/140 for b in BUDGETS},
        actual_new_model_calls=0,heldout_allowed=False,primary_budget_unchanged=1024,
        cost_warning='Partial generation/readout timestamps were measured inside completed full-1024 calls. They are not new end-to-end early-stop experiments. Prefix0 uses forced closing and is not identical to the separate direct interface.',
        scope='Retrospective descriptive stability audit. A stable or high-score prediction is not a proof of correctness; no selector or threshold is fitted here.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'focus_cases.json',key_cases);write_json(output/'metrics.json',result)
    print(json.dumps(dict(metrics=metrics,gated_transitions=changes),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
