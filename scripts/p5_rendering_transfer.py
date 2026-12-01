"""Frozen canonical P3 rendering on both held-out sets, with explicit budget fallback."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT,OUT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash,public_actor
from p5_context_pilot import prior_cases,sealed_run
from p5_pair_consistency import development_records
from p5_fixed_requests import validate
from p5_replacement_rules import replacements
from p5_origin_validation import veto
from p5_origin_iteration import LABELS


BASE=ROOT/'results/p5_rendering_control_v1'
DEST=ROOT/'results/p5_rendering_transfer_v1'
SPLITS={'framework_holdout':'holdout','ww_locked':'ww'}


def canonical(old,headers,native):
    state=old['state'];boundary='Observed excerpts in execution order:'
    if state.count(boundary)!=1:raise ValueError('ambiguous trajectory boundary')
    converted=state.replace(boundary,'Failed execution, in chronological order:',1)
    visible=list(re.finditer(r'^(s\d+) \| Agent ([^\n]+)\n',state,re.M))
    by_id={h['step_id']:h for h in headers}
    for match in visible:
        key,actor=match[1],match[2];marker=match[0]
        if converted.count(marker)!=1:raise ValueError('ambiguous step marker')
        converted=converted.replace(marker,f"{key} | Agent {actor} | {by_id[key]['kind']}\n[output]\n",1)
    q=old['questions']['decisive_step']
    return {**old,'state':converted,'questions':{'decisive_step':{**q,'instructions':native}}}


def sources():
    gate=read_json(BASE/'origins/metrics.json')
    return {**gate['source'],Path(__file__).name:sha256_file(__file__)}


def prepare(output):
    gate=read_json(BASE/'origins/metrics.json')
    if not gate['heldout_allowed'] or gate['primary']!='canonical_both':raise ValueError('development gate failed')
    for name,h in gate['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:raise ValueError('development source changed')
    # Reproduce every previously executed primary request exactly before transfer.
    dev=read_json(BASE/'inputs/plan.json');expect={c['parent_id']:c for c in dev['cases'] if c['variant']=='canonical_both'}
    public=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')['cases']+read_json(ROOT/'results/p5_origin_validation_v1/remaining_dev_inputs/public_cases.json')
    native={c['trace_id']:c['request']['questions']['decisive_step']['instructions'] for c in public}
    _,records=development_records()
    for r in records:
        if r['path_request'] and body_hash(canonical(r['path_request'],r['headers'],native[r['trace_id']]))!=expect[r['trace_id']]['request_sha256']:
            raise ValueError('transfer rendering differs from executed development requests')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'freeze.json',dict(development_gate_sha256=sha256_file(BASE/'origins/metrics.json'),
        sources=sources(),primary='canonical_both',budget=4096,
        budget_policy='Unchanged public evidence over budget at either stage keeps the frozen base prediction.'))
    for split,prefix in SPLITS.items():
        original,_=prior_cases(split);native={c['trace_id']:c['request']['questions']['decisive_step']['instructions'] for c in original['cases']}
        parent_path=ROOT/f'results/p5_origin_validation_v1/{prefix}_inputs/plan.json'
        parent=read_json(parent_path);validate(parent)
        old={c['trace_id']:c for c in parent['cases']};cases=[];fallback=[]
        for r in parent['records']:
            key=r['trace_id'];prior=old[key+'__path_review']['request'];request=None;tokens=0
            if prior:
                request=canonical(prior,r['headers'],native[key]);tokens=encoder.count_request(request)
                if tokens>4096:fallback.append(dict(trace_id=key,stage='review',tokens=tokens));request=None;tokens=0
            cases.append(dict(trace_id=key,request=request,request_sha256=body_hash(request) if request else None,input_tokens=tokens))
        plan={**parent,'cases':cases,'source':sources(),'budget':4096,'review_budget_fallback':fallback,
              'primary':'canonical_both','parent_input_sha256':sha256_file(parent_path),
              'freeze_sha256':sha256_file(output/'freeze.json')}
        path=output/f'{prefix}_plan.json';write_json(path,plan)
        print(json.dumps(dict(split=split,calls=sum(bool(c['request']) for c in cases),fallback=fallback,sha256=sha256_file(path))))


def sealed(path,run):
    plan=read_json(path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed stage differs')
    return plan,status,rows


def origins(path,run,output):
    plan,status,rows=sealed(path,run);records={r['trace_id']:r for r in plan['records']}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];fallback=[]
    for case in plan['cases']:
        key=case['trace_id'];row=rows[key]
        if not row['response']:continue
        base=records[key]['base_answer']['choice']
        choice=replacements(records[key]['base_answer'],row['response']['answers']['decisive_step'])[0]['margin_only']
        if choice==base:continue
        instruction=(f'Assess challenger step {choice} relative to all its preceding observed inputs. '
            f'The current attribution is {base}. Determine whether the challenger introduces a distinct '
            'consequential error, merely carries forward an upstream error, actually corrects it, or has '
            'insufficient evidence. Follow the observed dependency paths. Distinguish a correction of one '
            'error followed by a different new error. Use only the supplied observations.')
        request=dict(model='kev-4b',state=case['request']['state'],questions={'error_origin':dict(type='choice',instructions=instruction,criteria=LABELS)})
        tokens=encoder.count_request(request)
        if tokens>4096:fallback.append(dict(trace_id=key,stage='origin',tokens=tokens));continue
        cases.append(dict(trace_id=key,request=request,request_sha256=body_hash(request),input_tokens=tokens))
    result={**plan,'cases':cases,'origin_budget_fallback':fallback,'review_plan_sha256':status['plan_sha256'],'review_prediction_sha256':status['prediction_sha256']}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',result)
    print(json.dumps(dict(split=plan['split'],calls=len(cases),fallback=fallback,sha256=sha256_file(output/'plan.json'))))


def score(root):
    all_decisions={};all_plans={};run_rows={}
    for split,prefix in SPLITS.items():
        plan,status,rows=sealed(root/'inputs'/f'{prefix}_plan.json',root/f'{prefix}_review')
        origin,os,oo=sealed(root/f'{prefix}_origin_inputs/plan.json',root/f'{prefix}_origins')
        if origin['review_plan_sha256']!=status['plan_sha256'] or origin['review_prediction_sha256']!=status['prediction_sha256']:
            raise ValueError('stage dependencies differ')
        fallback={r['trace_id'] for r in plan['review_budget_fallback']+origin['origin_budget_fallback']};decisions=[]
        for r in plan['records']:
            key=r['trace_id'];base=r['base_answer']['choice'];choice=base;latency=0
            if rows[key]['response']:
                choice=replacements(r['base_answer'],rows[key]['response']['answers']['decisive_step'])[0]['margin_only'];latency=rows[key]['latency_ms']
                if choice!=base:
                    if key in fallback:choice=base
                    elif key not in oo:raise ValueError('required source judgment absent')
                    else:
                        latency+=oo[key]['latency_ms']
                        if veto(oo[key]['response']['answers']['error_origin']):choice=base
            actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
            decisions.append(dict(trace_id=key,base=base,pred_step_id=choice,pred_agent_id=actors[choice],
                                  valid_output=True,budget_fallback=key in fallback,added_latency_ms=latency))
        all_decisions[split]=decisions;all_plans[split]=plan;run_rows[split]=(rows,oo)
    out=root/'comparison';out.mkdir(exist_ok=False)
    for split,rows in all_decisions.items():write_jsonl(out/f'{split}_decisions.jsonl',rows)
    result={}
    # Both splits and both inference stages are complete before scoring.
    for split,decisions in all_decisions.items():
        plan=all_plans[split];labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/split/'scored_predictions.jsonl')}
        scored=[{**r,**score_pair(r,labels[r['trace_id']]),'base_correct':r['base'] in labels[r['trace_id']]['gold_step_ids']} for r in decisions]
        write_jsonl(out/f'{split}_scored.jsonl',scored)
        rr,oo=run_rows[split];responses=[r['response'] for r in [*rr.values(),*oo.values()] if r['response']]
        result[split]=dict(n=len(scored),step=sum(r['step_correct'] for r in scored),joint=sum(r['joint_correct'] for r in scored),
            replacements=sum(r['pred_step_id']!=r['base'] for r in scored),
            wrong_replacements=sum(r['pred_step_id']!=r['base'] and not r['step_correct'] for r in scored),
            harmed=sum(r['base_correct'] and not r['step_correct'] for r in scored),rescued=sum(not r['base_correct'] and r['step_correct'] for r in scored),
            budget_fallback=sum(r['budget_fallback'] for r in scored),new_model_calls=len(responses),
            mean_added_ms=sum(r['added_latency_ms'] for r in scored)/len(scored),
            peak_allocated_mib=max(r['measurement']['peak_vram_mb'] for r in responses),
            scope='New canonical review and source calls; frozen historical base predictions reused.')
    write_json(out/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','origins','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='origins':origins(a.plan,a.run,a.output)
    else:score(a.output)
