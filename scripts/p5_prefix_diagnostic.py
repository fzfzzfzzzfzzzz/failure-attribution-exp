"""Matched public mechanism tests of bounded reasoning versus immediate sequence scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file,digest
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_prefix_run import validate


DEST=ROOT/'results/p5_prefix_v1'
PARENTS={'goal':'p5_task_fidelity_v1','binding':'p5_temporal_binding_v1'}


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_reasoning_prompt.py','p5_prefix_run.py','serve_qwen_prefix.py','p5_reasoning_sampling.py','p5_prefix_readout.py','p5_prefix_engine.py','p2_common.py')}


def prepare(output):
    cases=[];parents={};index=0
    for kind,directory in PARENTS.items():
        path=ROOT/'results'/directory/'inputs/plan.json';p=read_json(path);parents[kind]=sha256_file(path)
        for c in p['cases']:
            q=next(iter(c['request']['questions'].values()))
            for mode in (('direct','think') if index%2==0 else ('think','direct')):
                request=dict(model='qwen3.5-4b:'+mode,state=c['request']['state'],questions={'decisive_step':q})
                cases.append(dict(trace_id=kind+'__'+c['trace_id']+'__'+mode,kind=kind,original_id=c['trace_id'],mode=mode,
                    request=request,request_sha256=body_hash(request),original_request_sha256=c['request_sha256']))
            index+=1
    manifest=ROOT/'results/p5_qwen_diagnostic_v1/qwen_p2_manifest.json'
    plan=dict(predictor='qwen',split='mechanism',budget=4096,max_reasoning_tokens=1024,primary_checkpoint=1024,descriptive_checkpoints=[0,128,512,1024],cases=cases,source=sources(),
        p3_protocol_hash=digest(frozen()),qwen_revision=read_json(manifest)['revision'],qwen_manifest_sha256=sha256_file(manifest),
        parent_plans=parents,scope='No attribution benchmark cases. Same classifier messages; direct versus fixed 1024-token-prefix readout; 0/128/512 checkpoints descriptive only. Complete candidate JSON likelihood scoring. Not full ThinkJev reproduction.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'draft_plan.json',plan);print(json.dumps(dict(calls=len(cases),draft_sha256=sha256_file(output/'draft_plan.json'))))


def audit(path,output):
    from transformers import AutoTokenizer
    from p5_reasoning_prompt import qwen_prompt
    from p2_common import JsonChoiceGrammar
    from p5_prefix_readout import EARLY_STOP
    plan=read_json(path);validate(plan);manifest_path=ROOT/'models/qwen_p2_manifest.json';manifest=read_json(manifest_path)
    if sha256_file(manifest_path)!=plan['qwen_manifest_sha256']:raise ValueError('model manifest differs')
    directory=ROOT/manifest['path']
    for f in manifest['files']:
        if f['file'] in ('tokenizer.json','tokenizer_config.json','chat_template.jinja') and sha256_file(directory/f['file'])!=f['sha256']:raise ValueError('tokenizer differs')
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    for c in plan['cases']:
        prompt,ids=qwen_prompt(c['request'],tokenizer)
        grammar=JsonChoiceGrammar(tokenizer,list(c['request']['questions']['decisive_step']['criteria']),32)
        max_candidate=max(map(len,grammar.paths.values()));extra=1024+len(tokenizer.encode(EARLY_STOP,add_special_tokens=False)) if c['mode']=='think' else 0
        if len(ids)+extra+max_candidate>4096:raise ValueError('full declared reasoning does not fit the fixed total budget')
        c.update(input_tokens=len(ids),prompt_sha256=__import__('hashlib').sha256(prompt.encode()).hexdigest(),maximum_conditioned_tokens=len(ids)+extra+max_candidate)
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(plan['cases']),max_input_tokens=max(c['input_tokens'] for c in plan['cases']),max_conditioned_tokens=max(c['maximum_conditioned_tokens'] for c in plan['cases']),sha256=sha256_file(output/'plan.json'))))


def score(path,run,output):
    p=read_json(path);validate(p);status,raw=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('complete sealed diagnostic missing')
    output.mkdir(parents=True,exist_ok=False)
    pending=[dict(trace_id=c['trace_id'],kind=c['kind'],mode=c['mode'],original_id=c['original_id'],valid_output=raw[c['trace_id']]['response']['valid_output'],
        answer=raw[c['trace_id']]['response']['answers']['decisive_step'],error=raw[c['trace_id']]['response']['error']) for c in p['cases']]
    write_jsonl(output/'decisions.jsonl',pending)
    for directory in PARENTS.values():
        if sha256_file(ROOT/'results'/directory/'fixtures/labels.json')!=read_json(ROOT/'results'/directory/'comparison/metrics.json')['labels_sha256']:raise ValueError('authored diagnostic labels changed')
    labels={kind:read_json(ROOT/'results'/directory/'fixtures/labels.json') for kind,directory in PARENTS.items()}
    scored=[{**r,'label':labels[r['kind']][r['original_id']]['label'],
        'correct':r['valid_output'] and r['answer']['choice']==labels[r['kind']][r['original_id']]['label']} for r in pending]
    metrics={}
    for kind in PARENTS:
        metrics[kind]={}
        for mode in ('direct','think'):
            rows=[r for r in scored if r['kind']==kind and r['mode']==mode];classes=sorted({r['label'] for r in rows})
            per_class={label:sum(r['correct'] for r in rows if r['label']==label) for label in classes}
            harmful=sum(r['valid_output'] and r['label'] in ('direct','subtask') and r['answer']['choice']=='changed' for r in rows) if kind=='goal' else sum(r['valid_output'] and r['label']!='target' and r['answer']['choice']=='target' for r in rows)
            correct=sum(r['correct'] for r in rows);allowed=(correct>=36 and min(per_class.values())>=8 and harmful<=1) if kind=='goal' else (correct>=27 and per_class['target']>=9 and harmful<=1)
            predictions=[raw[r['trace_id']] for r in rows]
            metrics[kind][mode]=dict(n=len(rows),correct=correct,per_class=per_class,invalid=sum(not r['valid_output'] for r in rows),harmful_classifications=harmful,
                development_extension_allowed=allowed,mean_ms=sum(r['latency_ms'] for r in predictions)/len(predictions),
                mean_reasoning_tokens=sum(r['response']['usage']['generated_tokens'] for r in predictions)/len(predictions),
                peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in predictions))
    pairs={}
    for r in scored:pairs.setdefault((r['kind'],r['original_id']),{})[r['mode']]=r
    comparison={kind:dict(thinking_fixes=sum(not p['direct']['correct'] and p['think']['correct'] for (k,_),p in pairs.items() if k==kind),
        thinking_harms=sum(p['direct']['correct'] and not p['think']['correct'] for (k,_),p in pairs.items() if k==kind)) for kind in PARENTS}
    curves={}
    for kind in PARENTS:
        curves[kind]={}
        for budget in ('0','128','512','1024'):
            chosen=[c for c in p['cases'] if c['kind']==kind and c['mode']=='think']
            reads=[raw[c['trace_id']]['response'].get('readouts',{}).get(budget) for c in chosen]
            curves[kind][budget]=dict(n=len(chosen),correct=sum(bool(rr) and rr['answer']['choice']==labels[kind][c['original_id']]['label'] for c,rr in zip(chosen,reads,strict=True)),
                natural=sum(bool(rr) and rr['ending']=='natural' for rr in reads),
                mean_conditioned_tokens=sum(rr['conditioned_input_tokens'] for rr in reads if rr)/len(chosen),
                mean_measured_prefix_generation_plus_readout_ms=sum(rr['generation_to_checkpoint_ms']+rr['readout_ms'] for rr in reads if rr)/len(chosen),
                note='Descriptive only; one full thought was generated and all checkpoint forwards actually cost extra.')
    report=dict(descriptive_curves=curves,primary_checkpoint=1024,metrics=metrics,paired_changes=comparison,actual_calls=len(raw),plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'],
        scope='Mechanism accuracy, not attribution accuracy. Existing Kev controls: I25=38/40, I37=24/30. Conditional sequence softmax is not calibration evidence.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','audit','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='audit':audit(a.plan,a.output)
    else:score(a.plan,a.run,a.output)
