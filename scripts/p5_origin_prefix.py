"""Bounded-thought origin mechanism control; all budgets and existing evidence fixed."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_prefix_run import validate


def prepare(output):
    origin=read_json(ROOT/'results/p5_origin_slots_v1/inputs/plan.json')
    parent=read_json(ROOT/'results/p5_prefix_v1/inputs/plan.json')
    cases=[]
    for i,c in enumerate(origin['cases']):
        for mode in (('direct','think') if i%2==0 else ('think','direct')):
            req={**c['request'],'model':'qwen3.5-4b:'+mode}
            cases.append(dict(trace_id=c['trace_id']+'__'+mode,original_id=c['trace_id'],mode=mode,request=req,request_sha256=body_hash(req)))
    p={k:v for k,v in parent.items() if k not in ('cases','source','parent_plans','scope')}
    p.update(cases=cases,source={**parent['source'],Path(__file__).name:sha256_file(__file__)},
        origin_parent_plan_sha256=sha256_file(ROOT/'results/p5_origin_slots_v1/inputs/plan.json'),
        local_labels_sha256=origin['local_labels_sha256'],native_prediction_sha256=origin['native_prediction_sha256'],
        primary='native-unclear-veto then fixed-1024 Qwen thinking choice',gate=dict(minimum_correct=10,maximum_regressions_from_native=0),
        scope='Original 12 origin mechanisms, fixed prefix interface. Raw direct/thinking controls; not failure-attribution performance. Lower prefix budgets descriptive only.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'draft_plan.json',p)
    print(json.dumps(dict(calls=len(cases),draft_sha256=sha256_file(output/'draft_plan.json'))))


def score(path,run,output):
    p=read_json(path);validate(p);status,raw=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete sealed run missing')
    ns,nr=sealed_run(ROOT/'results/p5_origin_diagnostic_v1/ft_run')
    if ns['prediction_sha256']!=p['native_prediction_sha256']:raise ValueError('native prediction changed')
    pending=[]
    for key in sorted({c['original_id'] for c in p['cases']}):
        native=nr[key]['response']['answers']['error_origin'];choices={'native':native['choice']}
        for mode in ('direct','think'):
            r=raw[key+'__'+mode]['response'];choices[mode]=r['answers']['decisive_step']['choice'] if r['valid_output'] else None
        choices['guarded_think']='unclear' if native['choice']=='unclear' else choices['think']
        pending.append(dict(trace_id=key,choices=choices,native_unclear_veto=native['choice']=='unclear'))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labelpath=ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json'
    if sha256_file(labelpath)!=p['local_labels_sha256']:raise ValueError('diagnostic labels changed')
    labels=read_json(labelpath);scored=[{**r,'label':labels[r['trace_id']]} for r in pending];metrics={}
    for method in pending[0]['choices']:
        correct=sum(r['choices'][method]==r['label'] for r in scored)
        regressions=[r['trace_id'] for r in scored if r['choices']['native']==r['label'] and r['choices'][method]!=r['label']]
        metrics[method]=dict(n=12,correct=correct,regressions_from_native=regressions,
            passed=correct>=p['gate']['minimum_correct'] and len(regressions)<=p['gate']['maximum_regressions_from_native'])
    curves={str(b):sum(r['response'].get('readouts',{}).get(str(b),{}).get('answer',{}).get('choice')==labels[c['original_id']]
        for c in p['cases'] if c['mode']=='think' for r in [raw[c['trace_id']]]) for b in (0,128,512,1024)}
    report=dict(metrics=metrics,primary='guarded_think',fresh_confirmation_allowed=metrics['guarded_think']['passed'],development_extension_allowed=False,
        descriptive_prefix_correct=curves,actual_calls=len(raw),mean_request_ms={m:sum(raw[c['trace_id']]['latency_ms'] for c in p['cases'] if c['mode']==m)/12 for m in ('direct','think')},
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),
        plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'],
        scope='Old 12-case mechanism control; even a pass requires fresh mechanism confirmation before real development transfer. All new calls were actually executed, including control calls.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
