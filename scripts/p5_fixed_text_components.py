"""Complete a same-information component baseline before claiming graph advances."""
import argparse
import json
from pathlib import Path
import time
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p3f_common import frozen
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_typed_paths_v2 import edges,relation
from p5_replacement_rules import replacements
from p5_transport_calibrate import evaluate,verify_features

FEATURES=ROOT/'results/p5_transport_v1/features'
TRAIN_STRICT=ROOT/'results/p5_prefix_consensus_v1/comparison/train_decisions.jsonl'
DEV_STRICT=ROOT/'results/p5_evidence_envelope_v1/comparison/decisions.jsonl'
DEV_TYPED=ROOT/'results/p5_typed_paths_v2/comparison/decisions.jsonl'
PRIMARY='strict_and_typed_margin'


def combine(base,strict,proposal):
    if strict!=base and proposal!=base and strict!=proposal:return base
    return strict if strict!=base else proposal


def select_components(base,strict,margin,typed):
    return dict(p3_kev=base,strict_text_local_position=strict,typed_margin=typed,
        strict_and_untyped_margin=combine(base,strict,margin),
        strict_and_typed_margin=combine(base,strict,typed))


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_typed_paths_v2.py',
        'p5_replacement_rules.py','p5_fixed_requests_wholehost.py','p5_transport_calibrate.py')}


def prepare(root):
    verify_features();template=read_json(ROOT/'results/p5_selective_confirmation_v1/inputs/plan.json')
    views={r['trace_id']:r['path_request'] for r in read_jsonl(FEATURES/'train_public_views.jsonl')}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for r in read_jsonl(FEATURES/'train_features.jsonl'):
        if r['route']!='review':continue
        req=views[r['trace_id']]
        if body_hash(req)!=r['path_request_sha256'] or set(req['questions']['decisive_step']['criteria'])!=set(r['pool']):
            raise ValueError('frozen train path/pool differs')
        n=encoder.count_request(req)
        if n>4096:raise ValueError('fixed path budget exceeded')
        cases.append(dict(trace_id=r['trace_id'],request=req,request_sha256=body_hash(req),input_tokens=n))
    if len(cases)!=92:raise ValueError('complete fixed train-review cohort required')
    plan=dict(split='original_train_fixed_path_components',tag=template['tag'],checkpoint=template['checkpoint'],
        p3_protocol_hash=template['p3_protocol_hash'],budget=4096,source=sources(),cases=cases,
        scope='Original92 training review path requests exactly as frozen in I46. No new evidence, candidate, order, route or prompt. Native P3 checkpoint. Labels and prior method choices are not sent to the model.')
    strict={r['trace_id']:r for r in read_jsonl(DEV_STRICT)}
    old={r['trace_id']:r for r in read_jsonl(DEV_TYPED)}
    seal=read_json(DEV_TYPED.parent/'seals.json')
    if seal['decisions_sha256']!=sha256_file(DEV_TYPED) or seal['source_sha256']!=sha256_file(ROOT/'scripts/p5_typed_paths_v2.py'):
        raise ValueError('typed parent seal/source differs')
    dev=[]
    for r in read_jsonl(FEATURES/'dev_features.jsonl'):
        key=r['trace_id'];base=r['base_answer']['choice'];s=strict[key];o=old[key]
        if s['selected']['p3_kev']!=base or o['selected']['p3_kev']!=base:raise ValueError('base differs')
        if r['route']=='review' and (r['state_sha256']!=s['state_sha256'] or r['state_sha256']!=o['state_sha256']):
            raise ValueError('same-evidence state differs')
        chosen=select_components(base,s['selected']['fixed_text_local_position'],o['selected']['path_margin'],o['selected']['typed_margin'])
        if any(v not in r['pool'] for v in chosen.values()):raise ValueError('outside fixed candidate pool')
        dev.append(dict(trace_id=key,route=r['route'],selected=chosen))
    parents=[FEATURES/n for n in ('manifest.json','train_features.jsonl','dev_features.jsonl','train_public_views.jsonl')]
    parents += [TRAIN_STRICT,TRAIN_STRICT.parent/'seal.json',DEV_STRICT,DEV_TYPED,DEV_TYPED.parent/'seals.json']
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir();write_json(root/'inputs/plan.json',plan)
    write_jsonl(root/'development_unscored.jsonl',dev)
    freeze=dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        plan_sha256=sha256_file(root/'inputs/plan.json'),development_decisions_sha256=sha256_file(root/'development_unscored.jsonl'),
        primary=PRIMARY,rule='Keep fixed local+position and I45 typed-margin proposals. If both replace base with different steps, return base. Otherwise use the available proposal. Margin threshold .15, credible-edge filter and all routes unchanged. Untyped-margin composition is a control. No I26 full-code witness and no source-verifier calls in this baseline.',
        training_gate='Calibration must strictly improve Step over strict local+position, Joint not lower, and zero strict-correct harm. Internal validation must not lose Step/Joint and zero strict-correct harm. No threshold selection. Training seen by P3, so this is a safety check, not independent generalization.',
        development_gate='Only after training gate, combined Step strictly above strict local+position and typed-margin alone and base, Joint not lower, zero base-correct harm and zero strict-correct harm. Old untyped-margin control reported regardless. Failed gate cannot be repaired by descriptive development scores.',
        scope='Exploratory baseline composition suggested by already-seen development outcomes. It may recover the extra0028 without the additional full program, but that possibility is NOT an independent discovery. Complete original train92 actual native path reads before any heldout activation. Reuse actual old development responses; no fictitious new model run. No finetuning.',
        costs='Count actual new native train path reads; reused base, local goal and development path costs remain. No blanket zero-cost claim and no unmeasured deployed latency claim.')
    write_json(root/'freeze.json',freeze)
    print(json.dumps(dict(new_train_calls=len(cases),frozen_development_decisions=len(dev),development_labels_read=False,
        plan_sha256=freeze['plan_sha256'],freeze_sha256=sha256_file(root/'freeze.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json');validate(plan);verify_features()
    if f['source']!=sources() or f['plan_sha256']!=sha256_file(root/'inputs/plan.json') or f['development_decisions_sha256']!=sha256_file(root/'development_unscored.jsonl'):
        raise ValueError('frozen source/input/decisions differ')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent differs')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=f['plan_sha256'] or list(raw)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('complete actual train run required')
    features={split:list(read_jsonl(FEATURES/f'{split}_features.jsonl')) for split in ('train','dev')}
    strict={r['trace_id']:r['selected']['strict_text_local_position'] for r in read_jsonl(TRAIN_STRICT)}
    requests={c['trace_id']:c['request'] for c in plan['cases']};train=[]
    for r in features['train']:
        start=time.perf_counter_ns();key=r['trace_id'];base=r['base_answer']['choice'];margin=base;typed=base;why=None
        if r['route']=='review':
            response=raw[key]['response'];answer=response['answers']['decisive_step']
            if set(answer['probabilities'])!=set(r['pool']):raise ValueError('response options differ')
            margin=replacements(r['base_answer'],answer)[0]['margin_only']
            why=relation(edges(requests[key]['state']),base,margin,True)
            typed=margin if why!='unconnected' else base
        chosen=select_components(base,strict[key],margin,typed)
        if any(v not in r['pool'] for v in chosen.values()) or r['route']!='review' and any(v!=base for v in chosen.values()):
            raise ValueError('candidate/route changed')
        train.append(dict(trace_id=key,route=r['route'],selected=chosen,typed_relation=why,cpu_ms=(time.perf_counter_ns()-start)/1e6))
    dev=list(read_jsonl(root/'development_unscored.jsonl'))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'train_decisions.jsonl',train);write_jsonl(output/'dev_decisions.jsonl',dev)
    write_json(output/'seal.json',dict(prediction_sha256=status['prediction_sha256'],freeze_sha256=sha256_file(root/'freeze.json'),
        train_decisions_sha256=sha256_file(output/'train_decisions.jsonl'),dev_decisions_sha256=sha256_file(output/'dev_decisions.jsonl'),labels_read=False))
    from prepare_p3_pilot import selected_labels
    metrics={};safety={};scored=[];all_decisions={'train':train,'dev':dev}
    for partition in ('calibration','validation','dev'):
        split='dev' if partition=='dev' else 'train'
        rows=[r for r in features[split] if split=='dev' or r['calibration_partition']==partition]
        labels=selected_labels({r['trace_id'] for r in rows});outcomes={};metrics[partition]={}
        for method in train[0]['selected']:
            dd={r['trace_id']:r['selected'][method] for r in all_decisions[split]}
            m,ss=evaluate(rows,dd,labels);metrics[partition][method]=m
            outcomes[method]={r['trace_id']:r for r in ss};scored.extend(dict(**r,partition=partition,method=method) for r in ss)
        main=metrics[partition][PRIMARY];st=metrics[partition]['strict_text_local_position']
        harms=sum(r['step_correct'] and not outcomes[PRIMARY][k]['step_correct'] for k,r in outcomes['strict_text_local_position'].items())
        passed=main['step']>=st['step'] and main['joint']>=st['joint'] and harms==0
        if partition=='calibration':passed &= main['step']>st['step']
        if partition=='dev':passed &= main['harmed']==0 and all(main['step']>metrics[partition][m]['step'] and main['joint']>=metrics[partition][m]['joint'] for m in ('strict_text_local_position','typed_margin','p3_kev'))
        safety[partition]=dict(passed=bool(passed),strict_correct_harms=harms)
    report=dict(metrics=metrics,safety=safety,heldout_allowed=all(v['passed'] for v in safety.values()),
        actual_new_train_model_calls=len(raw),new_development_model_calls=0,
        mean_new_path_ms_per_train_trace=sum(r['latency_ms'] for r in raw.values())/len(train),
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),
        scope=f['scope'],costs=f['costs'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
