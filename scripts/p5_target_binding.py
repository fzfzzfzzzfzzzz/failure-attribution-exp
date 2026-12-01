"""Controlled target binding with several different requests in one fixed context."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
import random
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p2_common import body_hash
from p5_task_fidelity import CRITERIA,INSTRUCTION


def sources():return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_task_fidelity.py','p5_fixed_requests.py')}


def prepare(output):
    fixture=ROOT/'results/p5_task_fidelity_v1/fixtures/public.json'
    public=read_json(fixture);groups=defaultdict(list)
    for r in public:groups[r['task']].append(r)
    if len(groups)!=10 or any(len(g)!=4 for g in groups.values()):raise ValueError('public grouping differs')
    rng=random.Random(20261115);cases=[];records=[]
    parent=read_json(ROOT/'results/p5_task_fidelity_v1/inputs/plan.json')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    for task,group in sorted(groups.items()):
        group=list(group);rng.shuffle(group);parts=['Task:\n'+task+'\n\nObserved requests in execution order:'];edges=[]
        for i,r in enumerate(group):
            one,two=f's{2*i+1:04d}',f's{2*i+2:04d}'
            parts.extend([one+' | Agent coordinator\n'+r['request'],two+' | Agent worker\nRequest received.'])
            edges.append(one+' -> '+two+': round dispatch')
        state='\n\n'.join(parts)+'\n\nInferred producer-to-consumer dependencies.\n'+'\n'.join(edges)
        for i,r in enumerate(group):
            step=f's{2*i+1:04d}'
            instruction=(INSTRUCTION+f' The original task is at the start of the record. Assess the delegated request at {step}. '
                'Other steps provide context, but classify this request only. If this step does not contain an identifiable delegated request, choose unclear.')
            anchor='Original task:\n'+task+'\n\nDelegated request at '+step+':\n'+r['request']+'\n\nFull observed record:\n'
            for variant,s in [('full',state),('anchored',anchor+state)]:
                request=dict(model='kev-4b',state=s,questions={'fidelity':dict(type='choice',instructions=instruction,criteria=CRITERIA)})
                tokens=encoder.count_request(request)
                if tokens>4096:raise ValueError('budget exceeded')
                cases.append(dict(trace_id=r['trace_id']+'__'+variant,parent_id=r['trace_id'],variant=variant,target=step,
                    request=request,request_sha256=body_hash(request),input_tokens=tokens))
            records.append(dict(trace_id=r['trace_id'],target=step,task_group=digest(task),full_state_sha256=digest(state)))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),source=sources(),
        budget=4096,cases=cases,records=records,fixture_sha256=sha256_file(fixture),seed=20261115)
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed run differs')
    pending=[dict(trace_id=c['trace_id'],parent_id=c['parent_id'],variant=c['variant'],target=c['target'],answer=rows[c['trace_id']]['response']['answers']['fidelity']) for c in plan['cases']]
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels_path=ROOT/'results/p5_task_fidelity_v1/fixtures/labels.json';labels=read_json(labels_path)
    scored=[{**r,**labels[r['parent_id']],'correct':r['answer']['choice']==labels[r['parent_id']]['label']} for r in pending]
    metrics={}
    for variant in ('full','anchored'):
        rr=[r for r in scored if r['variant']==variant];per_class={c:sum(r['correct'] for r in rr if r['label']==c) for c in CRITERIA}
        metrics[variant]=dict(n=len(rr),correct=sum(r['correct'] for r in rr),per_class=per_class,
            false_changed_on_valid=sum(r['label'] in ('direct','subtask') and r['answer']['choice']=='changed' for r in rr),
            prediction_counts=dict(Counter(r['answer']['choice'] for r in rr)),
            distinct_choices_by_family={f:len({r['answer']['choice'] for r in rr if r['family']==f}) for f in sorted({r['family'] for r in rr})})
    m=metrics['anchored'];allowed=m['correct']>=36 and m['correct']>=metrics['full']['correct'] and min(m['per_class'].values())>=8 and m['false_changed_on_valid']<=1
    report=dict(metrics=metrics,development_extension_allowed=allowed,actual_calls=len(rows),source=sources(),
        labels_sha256=sha256_file(labels_path),mean_call_ms=sum(r['latency_ms'] for r in rows.values())/len(rows),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),scope='Synthetic target-binding diagnostic, not attribution accuracy.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
