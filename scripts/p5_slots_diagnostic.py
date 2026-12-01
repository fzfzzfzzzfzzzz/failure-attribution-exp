"""Frozen public 70-case mechanism control for published single-token option readout."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file,digest
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_slots_run import validate
from p5_slot_control import rotated_rows
from p5_semif_vendor import encode_prompt


PARENTS={'goal':'p5_task_fidelity_v1','binding':'p5_temporal_binding_v1'}


def prepare(output):
    cases=[];parents={}
    for kind,name in PARENTS.items():
        path=ROOT/'results'/name/'inputs/plan.json';p=read_json(path);parents[kind]=sha256_file(path)
        for c in p['cases']:
            q=next(iter(c['request']['questions'].values()))
            request=dict(model='qwen3.5-4b:direct',state=c['request']['state'],questions={'decisive_step':q})
            cases.append(dict(trace_id=kind+'__'+c['trace_id'],kind=kind,original_id=c['trace_id'],request=request,request_sha256=body_hash(request),original_request_sha256=c['request_sha256']))
    manifest=ROOT/'results/p5_qwen_diagnostic_v1/qwen_p2_manifest.json'
    names=(Path(__file__).name,'p5_slots_run.py','serve_qwen_slots.py','p5_slot_control.py','p5_semif_vendor.py','p2_common.py')
    source={n:sha256_file(ROOT/'scripts'/n) for n in names}
    if source['p5_semif_vendor.py']!=sha256_file(ROOT/'vendor/thinkjev/src/thinkjev/_semif.py'):raise ValueError('published prompt/readout source was modified')
    plan=dict(predictor='qwen',split='mechanism',budget=4096,cases=cases,source=source,p3_protocol_hash=digest(frozen()),
        qwen_revision=read_json(manifest)['revision'],qwen_manifest_sha256=sha256_file(manifest),parent_plans=parents,
        primary='cyclic_geometric_mean',control='single_original_order',generation_tokens=0,
        scope='Public SemIf/ThinkJev direct-options-v1 interface control. Same evidence, criterion, descriptions; changed prompt template explicitly. No calibrated risk claim.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'draft_plan.json',plan);print(json.dumps(dict(calls=len(cases),sha256=sha256_file(output/'draft_plan.json'))))


def audit(path,output):
    from transformers import AutoTokenizer
    plan=read_json(path);validate(plan);m=ROOT/'models/qwen_p2_manifest.json'
    if sha256_file(m)!=plan['qwen_manifest_sha256']:raise ValueError('model manifest changed')
    manifest=read_json(m);directory=ROOT/manifest['path']
    for f in manifest['files']:
        if f['file'] in ('tokenizer.json','tokenizer_config.json','chat_template.jinja') and sha256_file(directory/f['file'])!=f['sha256']:raise ValueError('tokenizer changed')
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    for c in plan['cases']:
        enc=[encode_prompt(tokenizer,r,4096) for r in rotated_rows(c['request'])]
        if max(len(ids)+1 for ids,_,_ in enc)>4096:raise ValueError('answer position exceeds fixed budget')
        c.update(input_tokens=len(enc[0][0]),prompt_sha256=enc[0][2],rotation_input_tokens=[len(ids) for ids,_,_ in enc],rotation_prompt_hashes=[h for _,_,h in enc],slots=enc[0][1])
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(plan['cases']),candidate_forwards=sum(len(c['rotation_input_tokens']) for c in plan['cases']),max_input_tokens=max(max(c['rotation_input_tokens']) for c in plan['cases']),sha256=sha256_file(output/'plan.json'))))


def score(path,run,output):
    plan=read_json(path);validate(plan);status,raw=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('incomplete or mismatched run')
    output.mkdir(parents=True,exist_ok=False)
    pending=[dict(trace_id=c['trace_id'],original_id=c['original_id'],kind=c['kind'],answers=dict(single=raw[c['trace_id']]['response']['single_answer'],rotation=raw[c['trace_id']]['response']['answers']['decisive_step'])) for c in plan['cases']]
    write_jsonl(output/'decisions.jsonl',pending)
    for name in PARENTS.values():
        if sha256_file(ROOT/'results'/name/'fixtures/labels.json')!=read_json(ROOT/'results'/name/'comparison/metrics.json')['labels_sha256']:raise ValueError('mechanism labels changed')
    labels={k:read_json(ROOT/'results'/v/'fixtures/labels.json') for k,v in PARENTS.items()}
    scored=[{**r,'label':labels[r['kind']][r['original_id']]['label']} for r in pending];metrics={}
    for kind in PARENTS:
        rr=[r for r in scored if r['kind']==kind];metrics[kind]={}
        for mode in ('single','rotation'):
            classes=sorted({r['label'] for r in rr});per={x:sum(r['answers'][mode]['choice']==x for r in rr if r['label']==x) for x in classes}
            correct=sum(per.values());bad=sum(r['label'] in ('direct','subtask') and r['answers'][mode]['choice']=='changed' for r in rr) if kind=='goal' else sum(r['label']!='target' and r['answers'][mode]['choice']=='target' for r in rr)
            passed=(correct>=36 and min(per.values())>=8 and bad<=1) if kind=='goal' else (correct>=27 and per['target']>=9 and bad<=1)
            metrics[kind][mode]=dict(n=len(rr),correct=correct,per_class=per,harmful_classifications=bad,development_extension_allowed=passed,
                mean_request_ms=sum(raw[r['trace_id']]['latency_ms'] for r in rr)/len(rr),
                mean_single_forward_ms=sum(raw[r['trace_id']]['response']['rotations'][0]['forward_ms'] for r in rr)/len(rr))
    report=dict(metrics=metrics,actual_calls=len(raw),actual_candidate_forwards=sum(r['response']['usage']['candidate_forwards'] for r in raw.values()),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),prediction_sha256=status['prediction_sha256'],plan_sha256=sha256_file(path),
        scope='Mechanism diagnostic, not failure attribution score; published interface control, not a new algorithm. No generated tokens; each rotation is a full forward.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','audit','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='audit':audit(a.plan,a.output)
    else:score(a.plan,a.run,a.output)
