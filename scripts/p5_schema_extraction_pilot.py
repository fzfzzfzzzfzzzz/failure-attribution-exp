"""Task-only schema applicability pilot on public mechanisms and fixed train tasks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run
from p5_local_goal import extract


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_schema_quotes.py',
        'p5_schema_generation_run.py','p5_local_goal.py')}


def prepare(root):
    tasks={};parents=[]
    for name in ('p5_identity_survival_v1','p5_fresh_repair_stress_v2','p5_selective_confirmation_v1'):
        path=ROOT/'results'/name/'public_fixture.json';parents.append(path)
        for r in read_json(path):
            if not r['state'].startswith('Task:\n') or r['state'].count('\n\nObserved trajectory:')!=1:raise ValueError('public boundaries differ')
            task=r['state'][len('Task:\n'):].partition('\n\nObserved trajectory:')[0]
            h=hashlib.sha256(task.encode()).hexdigest()
            tasks.setdefault(('mechanism',h),dict(task=task,task_sha256=h,population='mechanism',uses=[]))['uses'].append(dict(source=name,trace_id=r['trace_id']))
    if len(tasks)!=20:raise ValueError('expected twenty distinct mechanism tasks')
    feature=ROOT/'results/p5_transport_v1/features/train_features.jsonl'
    view=ROOT/'results/p5_transport_v1/features/train_public_views.jsonl';parents += [feature,view]
    features={r['trace_id']:r for r in read_jsonl(feature) if r['route']=='review'}
    views={r['trace_id']:r['path_request'] for r in read_jsonl(view)};training={}
    for key,r in features.items():
        task,_,_=extract(views[key]['state'],r['nodes'][0]);h=hashlib.sha256(task.encode()).hexdigest()
        training.setdefault(h,dict(task=task,task_sha256=h,population='train',uses=[]))['uses'].append(dict(source='original_training_review',trace_id=key))
    for h in sorted(training)[:20]:tasks[('train',h)]=training[h]
    if len(tasks)!=40:raise ValueError('expected forty distinct pilot tasks')
    cases=list(tasks.values());random.Random(202611150100).shuffle(cases)
    for i,c in enumerate(cases,1):c['trace_id']=f'schema_{i:04d}'
    qwen=ROOT/'results/p5_identity_capacity_v2/qwen4b_inputs/plan.json';parents.append(qwen)
    plan=dict(split='schema_mechanism_train_pilot',model_revision=read_json(qwen)['qwen_revision'],
        budget=4096,max_new_tokens=1024,source=sources(),cases=cases,
        scope='Only public TASK strings are sent to schema generation. No observed trajectory, attribution labels, reference answers, prior predictions or manual property tables. Twenty authored mechanism tasks plus twenty unique original-training review tasks selected by task SHA256 order. No test/dev task extraction.')
    root.mkdir(parents=True,exist_ok=False);(root/'unaudited_inputs').mkdir()
    write_json(root/'unaudited_inputs/plan.json',plan)
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        unaudited_plan_sha256=sha256_file(root/'unaudited_inputs/plan.json'),scope=plan['scope'],
        protocol='Qwen3.5-4B fixed revision, direct greedy generation, up to1024 new tokens, input+output<=4096, no cross-request prefix cache. Strict JSON and exact task-quote grounding; retain rejected items/raw output. Prompt and selection frozen before model outputs. CPU tokenizer audit must precede GPU execution.',
        preregistered_analysis='Report completion/JSON/quote-grounding/nonempty coverage by population, all accepted/rejected schemas, latency and memory. Quote grounding does not prove semantic validity or completeness. This is applicability diagnosis, not failure-attribution accuracy; no heldout permission. Do not amortize repeated task schemas to claim single-trace speed without reporting both costs.'))
    print(json.dumps(dict(tasks=len(cases),populations=dict(Counter(c['population'] for c in cases)),unaudited_plan_sha256=sha256_file(root/'unaudited_inputs/plan.json'),freeze_sha256=sha256_file(root/'freeze.json'))))


def summarize(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json')
    if f['source']!=sources():raise ValueError('source changed')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('public parent changed')
    if plan['unaudited_plan_sha256']!=f['unaudited_plan_sha256']:raise ValueError('CPU audit parent differs')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(root/'inputs/plan.json') or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('complete extraction run required')
    rows=[dict(trace_id=c['trace_id'],population=c['population'],task=c['task'],uses=c['uses'],
        task_sha256=c['task_sha256'],**raw[c['trace_id']]) for c in plan['cases']]
    report={}
    for group in ('mechanism','train'):
        rr=[r for r in rows if r['population']==group]
        report[group]=dict(n=len(rr),finished=sum(r['response']['finished'] for r in rr),
            json_valid=sum(r['response']['parsed']['json_valid'] for r in rr),
            with_accepted_schema=sum(bool(r['response']['parsed']['accepted']) for r in rr),
            accepted_items=sum(len(r['response']['parsed']['accepted']) for r in rr),
            rejected_items=sum(len(r['response']['parsed']['rejected']) for r in rr),
            mean_generation_ms=sum(r['latency_ms'] for r in rr)/len(rr),
            mean_generated_tokens=sum(r['response']['usage']['generated_tokens'] for r in rr)/len(rr))
    result=dict(populations=report,actual_model_calls=len(rows),warmup_calls_excluded=1,
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows),
        prediction_sha256=status['prediction_sha256'],private_labels_read=False,heldout_allowed=False,
        interpretation='A nonempty exact-quote schema is not necessarily the correct or complete property abstraction. No attribution score or automatic promotion is implied. Inspect omitted/core versus boilerplate fields before downstream inference.')
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'schemas.jsonl',rows);write_json(output/'metrics.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','summarize'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:summarize(a.root,a.output)
