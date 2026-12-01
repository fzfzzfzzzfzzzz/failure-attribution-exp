"""Apply the frozen I35 local reader on already-sealed training public views."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p5_observation_transfer import build,sources
from p5_pair_consistency import development_records
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_goal_events import select


def choices(records,cases,raw):
    result=[]
    for r in records:
        key=r['trace_id'];base=r['base_answer']['choice'];info=r['eligibility']
        answers={c['step_id']:raw[c['trace_id']]['response']['answers']['fidelity'] for c in cases if c['parent_id']==key}
        proposed,events=(None,{}) if r['budget_fallback'] else select(info,answers,r['pool'])
        first=info['sources'][0] if info['sources'] else None
        earliest=first if first in r['pool'] and not info['missing'] and not r['budget_fallback'] else base
        result.append(dict(trace_id=key,selected=dict(p3_kev=base,expanded_goal=proposed or base,earliest_request=earliest),
            events=events,proposal=proposed,budget_fallback=r['budget_fallback'],eligibility=info))
    return result


def prepare(output):
    from p5_transport_calibrate import verify_features
    verify_features();encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);_,dev=development_records()
    dc,dr=build(dev,encoder);expected=[];raw={};parents={}
    for directory in ('p5_local_goal_v1','p5_request_coverage_v1'):
        path=ROOT/'results'/directory/'inputs/plan.json';p=read_json(path);validate(p);status,rows=sealed_run(ROOT/'results'/directory/'run')
        if status['plan_sha256']!=sha256_file(path):raise ValueError('old reader plan changed')
        raw.update(rows);expected+=p['cases'];parents[directory]=dict(plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'])
    if {c['trace_id']:c['request_sha256'] for c in dc}!={c['trace_id']:c['request_sha256'] for c in expected}:raise ValueError('development request parity failed')
    decisions=choices(dr,dc,raw);prior={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_request_coverage_v1/comparison/decisions.jsonl')}
    if any(r['selected']['expanded_goal']!=prior[r['trace_id']]['selected']['expanded_goal'] for r in decisions):raise ValueError('development policy parity failed')
    feature_path=ROOT/'results/p5_transport_v1/features/train_features.jsonl';features=list(read_jsonl(feature_path))
    views={r['trace_id']:r['path_request'] for r in read_jsonl(ROOT/'results/p5_transport_v1/features/train_public_views.jsonl')}
    records=[{k:r[k] for k in ('trace_id','route','pool','headers','base_answer','group_id','framework','calibration_partition')}|dict(path_request=views[r['trace_id']]) for r in features]
    cases,records=build(records,encoder);parent=read_json(ROOT/'results/p5_request_coverage_v1/inputs/plan.json')
    code={**sources(),**{n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_fixed_requests_wholehost.py')}}
    plan=dict(split='train',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),source=code,budget=4096,cases=cases,records=records,
        development_request_parity=len(dc),development_decision_parity=len(decisions),parent_seals=parents,training_features_sha256=sha256_file(feature_path),
        scope='Frozen I35 policy transfer to original training inputs only. No parameter fitting or benchmark-label input.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan);write_jsonl(output/'development_parity.jsonl',decisions)
    print(json.dumps(dict(calls=len(cases),traces=len(records),queried_traces=len({c['parent_id'] for c in cases}),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(path,run,output):
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    p=read_json(path);validate(p);status,raw=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('actual inference incomplete')
    decisions=choices(p['records'],p['cases'],raw);output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',decisions)
    labels=selected_labels({r['trace_id'] for r in p['records']});report={};scored=[]
    for name,rows in [('all',p['records'])]+[(part,[r for r in p['records'] if r['calibration_partition']==part]) for part in ('calibration','validation')]:
        report[name]={}
        for method in decisions[0]['selected']:
            report[name][method],rr=evaluate(rows,{r['trace_id']:r['selected'][method] for r in decisions},labels)
            if name=='all':scored.extend({**r,'method':method} for r in rr)
    metrics=dict(metrics=report,actual_new_calls=len(raw),development_request_parity=p['development_request_parity'],development_decision_parity=p['development_decision_parity'],
        class_choices=dict(Counter(r['response']['answers']['fidelity']['choice'] for r in raw.values())),
        mean_added_model_ms=sum(r['latency_ms'] for r in raw.values())/len(p['records']),peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),
        plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'],scope='Post-seal training audit only; no new attribution labels, fitting, finetuning, or generalization claim.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',metrics);print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
