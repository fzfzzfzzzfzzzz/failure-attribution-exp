"""Mechanism compatibility check for scoped audit framing; no new evidence."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_prefix_run import validate
from p5_origin_confirmation import GATE,CLASSES
from p5_reasoning_sampling import sampler_seed

PARENT=ROOT/'results/p5_origin_confirmation_v1'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_reasoning_prompt_scoped.py',
        'p5_scoped_prefix_engine.py','serve_qwen_scoped.py','p5_prefix_run_scoped.py')}


def prepare(output):
    path=PARENT/'qwen_inputs/plan.json';parent=read_json(path);validate(parent)
    status,raw=sealed_run(PARENT/'qwen_run')
    native_status,_=sealed_run(PARENT/'native_run')
    if status['plan_sha256']!=sha256_file(path):raise ValueError('original parent differs')
    cases=[]
    for c in parent['cases']:
        if c['mode']!='think':continue
        current={k:v for k,v in c.items() if k not in ('input_tokens','prompt_sha256','maximum_conditioned_tokens')}
        current['unchanged_sampler_seed']=sampler_seed(c['request'])
        cases.append(current)
    p={**parent,'cases':cases,'source':{**parent['source'],**sources()},
        'scope':'Same 48 I62 observed states, candidate meanings/order, raw request bodies and sampler seeds. Only system/user framing changes. Total 4096 and thought1024 unchanged. No new evidence or benchmark labels.',
        'formatter':'p5_reasoning_prompt_scoped.qwen_prompt'}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'draft_plan.json',p)
    write_json(output/'freeze.json',dict(source=sources(),parent_plan_sha256=sha256_file(path),
        parent_prediction_sha256=status['prediction_sha256'],parent_label_sha256=sha256_file(PARENT/'local_labels.json'),
        native_plan_sha256=sha256_file(PARENT/'native_inputs/plan.json'),native_prediction_sha256=native_status['prediction_sha256'],
        gate=GATE,primary='scoped_guarded',
        rule='Same native unclear veto and original I62 class gate. Also at most one original guarded-correct regression. No prefix selection.',
        scope='Compatibility cases already observed; not fresh validation or novel algorithm. The subsequent original-development control requires a separate activation plan and cannot go directly to heldout.'))
    print(json.dumps(dict(calls=len(cases),draft_sha256=sha256_file(output/'draft_plan.json'))))


def audit(path,output):
    import p5_reasoning_prompt as prompt_module
    from p5_reasoning_prompt_scoped import qwen_prompt
    from p5_prefix_diagnostic import audit as original_audit
    original=prompt_module.qwen_prompt
    try:
        prompt_module.qwen_prompt=qwen_prompt
        original_audit(path,output)
    finally:prompt_module.qwen_prompt=original


def score(root,output):
    f=read_json(root/'freeze.json');p=read_json(root/'inputs/plan.json');validate(p)
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('framing freeze changed')
    status,raw=sealed_run(root/'run');old_status,old=sealed_run(PARENT/'qwen_run');native_status,native=sealed_run(PARENT/'native_run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('new sealed run incomplete')
    if old_status['prediction_sha256']!=f['parent_prediction_sha256'] or sha256_file(PARENT/'qwen_inputs/plan.json')!=f['parent_plan_sha256']:raise ValueError('old run changed')
    np=read_json(PARENT/'native_inputs/plan.json')
    if native_status['plan_sha256']!=sha256_file(PARENT/'native_inputs/plan.json') or native_status['plan_sha256']!=f['native_plan_sha256'] or native_status['prediction_sha256']!=f['native_prediction_sha256']:raise ValueError('native parent changed')
    pending=[]
    for c in p['cases']:
        key=c['original_id'];n=native[key]['response']['answers']['error_origin']['choice']
        current=raw[c['trace_id']]['response'];previous=old[c['trace_id']]['response']
        if current['valid_output'] and (current['sampling']['seed']!=c['unchanged_sampler_seed'] or current['sampling']!=previous['sampling']):raise ValueError('paired sampler differs')
        new=current['answers']['decisive_step']['choice'] if current['valid_output'] else None
        prev=previous['answers']['decisive_step']['choice'] if previous['valid_output'] else None
        pending.append(dict(trace_id=key,choices=dict(native=n,original=prev,scoped=new,
            original_guarded='unclear' if n=='unclear' else prev,scoped_guarded='unclear' if n=='unclear' else new),
            paired_seed=current.get('sampling',{}).get('seed'),expected_seed=c['unchanged_sampler_seed'],
            old_prompt_sha256=previous['prompt_sha256'],new_prompt_sha256=current['prompt_sha256']))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(decision_sha256=sha256_file(output/'decisions.jsonl'),prediction_sha256=status['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(PARENT/'local_labels.json')!=f['parent_label_sha256']:raise ValueError('labels changed')
    labels=read_json(PARENT/'local_labels.json');scored=[{**r,'label':labels[r['trace_id']]} for r in pending];metrics={}
    for method in pending[0]['choices']:
        per={k:sum(r['label']==k and r['choices'][method]==k for r in scored) for k in CLASSES}
        regress=sum(r['choices']['native']==r['label'] and r['choices'][method]!=r['label'] for r in scored)
        oldreg=sum(r['choices']['original_guarded']==r['label'] and r['choices'][method]!=r['label'] for r in scored)
        falseintro=sum(r['label']!='introduced' and r['choices'][method]=='introduced' for r in scored)
        metrics[method]=dict(n=48,correct=sum(per.values()),per_class=per,native_regressions=regress,original_guarded_regressions=oldreg,
            false_introduced=falseintro,passed=sum(per.values())>=GATE['correct'] and min(per.values())>=GATE['minimum_per_class'] and
            regress<=GATE['maximum_native_regressions'] and falseintro<=GATE['maximum_false_introduced'] and oldreg<=1)
    report=dict(metrics=metrics,primary=f['primary'],development_control_allowed=metrics[f['primary']]['passed'],
        actual_new_calls=len(raw),mean_new_ms=sum(r['latency_ms'] for r in raw.values())/48,
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),scope=f['scope'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','audit','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--root',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='audit':audit(a.plan,a.output)
    else:score(a.root,a.output)
