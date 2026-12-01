"""Separate semantic classification from free-text output-label encoding."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run


def prepare(output):
    parent_path=ROOT/'results/p5_qwen_diagnostic_v1/inputs/kev_plan.json'
    parent=read_json(parent_path);validate(parent)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[]
    for c in parent['cases']:
        if c['kind']!='origin' or '__' in c['parent_id']:continue
        q=c['request']['questions']['decisive_step']
        mapping={f's{i+1:04d}':label for i,label in enumerate(q['criteria'])}
        criteria={code:label+': '+q['criteria'][label] for code,label in mapping.items()}
        request={**c['request'],'questions':{'decisive_step':{**q,'criteria':criteria}}}
        cases.append(dict(trace_id=c['trace_id'],parent_id=c['parent_id'],kind='origin',label_decode=mapping,
                          request=request,request_sha256=body_hash(request),kev_input_tokens=encoder.count_request(request)))
    plan={**parent,'predictor':'draft','cases':cases,'records':[],
          'source':{**parent['source'],Path(__file__).name:sha256_file(__file__)},
          'parent_plan_sha256':sha256_file(parent_path),
          'purpose':'Output-identifier control on 12 synthetic cases; names remain in descriptions; no evidence changes.'}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),sha256=sha256_file(output/'plan.json'))))


def score(inputs,qwen_run,kev_run,output):
    plans={m:read_json(inputs/f'{m}_plan.json') for m in ('qwen','kev')};outputs={}
    for method,run in (('qwen',qwen_run),('kev',kev_run)):
        plan=plans[method];validate(plan);status,rows=sealed_run(run)
        if status['plan_sha256']!=sha256_file(inputs/f'{method}_plan.json') or list(rows)!=[c['trace_id'] for c in plan['cases']]:
            raise ValueError('sealed output mismatch')
        outputs[method]=rows
    if [c['request_sha256'] for c in plans['qwen']['cases']]!=[c['request_sha256'] for c in plans['kev']['cases']]:raise ValueError('paired input differs')
    labels=read_json(ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json')
    rows=[]
    for c in plans['kev']['cases']:
        chosen={m:c['label_decode'][outputs[m][c['trace_id']]['response']['answers']['decisive_step']['choice']] for m in outputs}
        rows.append(dict(trace_id=c['parent_id'],selected=chosen,gold=labels[c['parent_id']],
                         correct={m:s==labels[c['parent_id']] for m,s in chosen.items()}))
    metrics=dict(n=len(rows),correct={m:sum(r['correct'][m] for r in rows) for m in outputs},
                 unique_outputs={m:sorted({r['selected'][m] for r in rows}) for m in outputs})
    output.mkdir(parents=True,exist_ok=False);write_json(output/'metrics.json',metrics);write_jsonl(output/'cases.jsonl',rows)
    print(json.dumps(metrics));print(json.dumps(rows,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--inputs',type=Path);p.add_argument('--qwen-run',type=Path);p.add_argument('--kev-run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.inputs,a.qwen_run,a.kev_run,a.output)
