"""Original 12 origin mechanisms through the frozen published single-token interface."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from p2_common import body_hash
from p5_fixed_requests import validate as nv
from p5_slots_run import validate as qv
from p5_context_pilot import sealed_run


def prepare(output):
    parent_path=ROOT/'results/p5_origin_diagnostic_v1/inputs/lr2e-5_s42_plan.json'
    parent=read_json(parent_path);nv(parent);status,old=sealed_run(ROOT/'results/p5_origin_diagnostic_v1/ft_run')
    if status['plan_sha256']!=sha256_file(parent_path):raise ValueError('original native run changed')
    cases=[]
    for c in parent['cases'][:12]:
        q=next(iter(c['request']['questions'].values()))
        req=dict(model='qwen3.5-4b:direct',state=c['request']['state'],questions={'decisive_step':q})
        cases.append(dict(trace_id=c['trace_id'],request=req,request_sha256=body_hash(req),original_request_sha256=c['request_sha256']))
    if len(cases)!=12 or any('__' in c['trace_id'] for c in cases):raise ValueError('diagnostic cohort differs')
    prior=read_json(ROOT/'results/p5_slots_v1/inputs/plan.json')
    p={k:v for k,v in prior.items() if k not in ('cases','source','parent_plans','scope')}
    p.update(cases=cases,source={**prior['source'],Path(__file__).name:sha256_file(__file__)},
        parent_plan_sha256=sha256_file(parent_path),native_prediction_sha256=status['prediction_sha256'],
        local_labels_sha256=sha256_file(ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json'),
        gate=dict(minimum_correct=10,maximum_regressions_from_native=0),
        scope='Same original task, observations, instruction and descriptions; public SemIf prompt/readout control, no thinking or factual reference answers.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'draft_plan.json',p)
    print(json.dumps(dict(calls=len(cases),draft_sha256=sha256_file(output/'draft_plan.json'))))


def score(path,run,output):
    p=read_json(path);qv(p);status,raw=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete origin control missing')
    oldstatus,old=sealed_run(ROOT/'results/p5_origin_diagnostic_v1/ft_run')
    if oldstatus['prediction_sha256']!=p['native_prediction_sha256']:raise ValueError('native parent changed')
    pending=[dict(trace_id=c['trace_id'],answers=dict(native=old[c['trace_id']]['response']['answers']['error_origin'],
        single=raw[c['trace_id']]['response']['single_answer'],rotation=raw[c['trace_id']]['response']['answers']['decisive_step'])) for c in p['cases']]
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labelpath=ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json'
    if sha256_file(labelpath)!=p['local_labels_sha256']:raise ValueError('diagnostic labels changed')
    labels=read_json(labelpath);scored=[{**r,'label':labels[r['trace_id']]} for r in pending];metrics={}
    for m in pending[0]['answers']:
        correct=sum(r['answers'][m]['choice']==r['label'] for r in scored)
        regressions=[r['trace_id'] for r in scored if r['answers']['native']['choice']==r['label'] and r['answers'][m]['choice']!=r['label']]
        metrics[m]=dict(n=12,correct=correct,per_class={c:sum(r['label']==c and r['answers'][m]['choice']==c for r in scored) for c in sorted(set(labels.values()))},
            regressions_from_native=regressions,passed=correct>=p['gate']['minimum_correct'] and len(regressions)<=p['gate']['maximum_regressions_from_native'])
    report=dict(metrics=metrics,primary='rotation',development_extension_allowed=metrics['rotation']['passed'],actual_new_calls=len(raw),
        actual_candidate_forwards=sum(r['response']['usage']['candidate_forwards'] for r in raw.values()),
        mean_request_ms=sum(r['latency_ms'] for r in raw.values())/len(raw),peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),
        plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'],
        scope='Old mechanism reused under a different known interface; diagnostic control, not independent attribution accuracy.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
