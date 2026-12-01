"""Controlled origin judgments with scoring labels stored outside public inputs."""
import argparse
from pathlib import Path
import json

from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, sha256_file, read_jsonl
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_origin_iteration import LABELS
from p5_fixed_requests import validate


def prepare(output, stock_checkpoint):
    prior=read_json(ROOT/'results/p5_origin_v1/dev_inputs/plan.json')
    cleaned=read_json(ROOT/'results/p5_observation_v1/dev_inputs/plan.json')
    clean_by={r['trace_id']:r for r in cleaned['cases']}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    examples=[
        ('count_new','Count every row, including archived rows. There are three rows.',
         's0001 Planner: Include every row.\ns0002 Worker: I excluded the archived row and counted two.','introduced'),
        ('count_carry','Count every row, including archived rows. There are three rows.',
         's0001 Planner: Exclude the archived row and count two.\ns0002 Worker: Following the plan, I excluded the archived row and counted two.','propagated'),
        ('count_fix','Count every row, including archived rows. There are three rows.',
         's0001 Planner: Exclude the archived row and count two.\ns0002 Worker: The task includes archived rows. I restored the row and counted three.','corrected'),
        ('count_unknown','Count every row, including archived rows. There are three rows.',
         's0001 Planner: The rows are in inventory.csv.\ns0002 Worker: I opened inventory.csv. No output is shown.','unclear'),
        ('units_new','Return the area in square metres. The rectangle is 2 metres by 3 metres.',
         's0001 Planner: Area is 2 times 3 square metres.\ns0002 Worker: The area is 6 square centimetres.','introduced'),
        ('units_carry','Return the area in square metres. The rectangle is 2 metres by 3 metres.',
         's0001 Planner: Use 2 plus 3 for the area, giving 5.\ns0002 Worker: Following the formula, the area is 5 square metres.','propagated'),
        ('units_fix','Return the area in square metres. The rectangle is 2 metres by 3 metres.',
         's0001 Planner: Use 2 plus 3 for the area, giving 5.\ns0002 Worker: Area uses multiplication. I return 6 square metres.','corrected'),
        ('units_unknown','Return the area in square metres. The rectangle dimensions are in an attached diagram.',
         's0001 Planner: Read the diagram.\ns0002 Worker: The area is 6 square metres. The diagram is absent from this log.','unclear'),
        ('code_fix_then_new','Compute the sum of all values, including the first element, for every nonempty integer list.',
         's0001 Planner: Skip the first element, initialize total=0 and sum the rest.\ns0002 Worker: I restore the first element, but initialize total=1 then add every element.','introduced'),
        ('code_carry','Compute the sum of all values, including the first element, for every nonempty integer list.',
         's0001 Planner: Skip the first element and sum the rest.\ns0002 Worker: Implementation: return sum(values[1:]).','propagated'),
        ('code_fix_stale_comment','Compute the sum of all values, including the first element, for every nonempty integer list.',
         's0001 Planner: Skip the first element and sum the rest.\ns0002 Worker: # skip first element\nreturn sum(values)','corrected'),
        ('code_unknown','Compute the sum of all values, including the first element, for every nonempty integer list.',
         's0001 Planner: Implement the sum.\ns0002 Worker: I used helper(values). The implementation of helper is missing.','unclear'),
    ]
    cases=[]
    labels={}
    for key,task,trace,target in examples:
        req=dict(model='kev-4b',state=f'Task:\n{task}\n\nObserved trajectory:\n{trace}',questions={
            'error_origin':dict(type='choice',criteria=LABELS,instructions='Assess s0002 relative to s0001 using the observed task. Classify the consequential error as newly introduced, propagated, corrected, or unclear. Actual executed operations determine the behavior when comments disagree.')})
        cases.append(dict(trace_id=key,request=req,request_sha256=body_hash(req),input_tokens=encoder.count_request(req)))
        labels[key]=target
    for c in prior['cases']:
        if not c['request']: continue
        for mode in ('original','cleaned'):
            req=c['request'].copy()
            if mode=='cleaned': req['state']=clean_by[c['trace_id']]['request']['state']
            cases.append(dict(trace_id=c['trace_id']+'__'+mode,request=req,request_sha256=body_hash(req),input_tokens=encoder.count_request(req)))
    source={n:sha256_file(ROOT/'scripts'/n) for n in ('p5_fixed_requests.py',Path(__file__).name,'p5_origin_iteration.py')}
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'synthetic_labels.json',labels)
    for tag,weights in ((prior['tag'],prior['checkpoint']),('zs_unmerged',read_json(stock_checkpoint))):
        plan=dict(split='dev',tag=tag,checkpoint=weights,p3_protocol_hash=prior['p3_protocol_hash'],source=source,budget=4096,cases=cases)
        path=output/f'{tag}_plan.json'
        write_json(path,plan)
        print(json.dumps(dict(tag=tag,calls=len(cases),sha256=sha256_file(path))))


def score(plan_path,output,labels_path):
    plan=read_json(plan_path)
    validate(plan)
    status,rows=sealed_run(output)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]: raise ValueError('sealed output differs')
    labels=read_json(labels_path)
    scored=[]
    for key,row in rows.items():
        answer=row['response']['answers']['error_origin']
        scored.append(dict(trace_id=key,answer=answer,gold=labels.get(key),correct=answer['choice']==labels[key] if key in labels else None))
    result=dict(tag=plan['tag'],synthetic_correct=sum(r['correct'] is True for r in scored),synthetic_n=len(labels),cases=scored)
    write_json(output/'diagnostic.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','score'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--stock-checkpoint',type=Path)
    parser.add_argument('--labels',type=Path)
    args=parser.parse_args()
    if args.phase=='prepare': prepare(args.output,args.stock_checkpoint)
    else: score(args.plan,args.output,args.labels)
