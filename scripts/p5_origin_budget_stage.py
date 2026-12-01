"""Bounded origin-stage recovery for requests that exceed the fixed input budget."""
import argparse
from pathlib import Path
import json

from p3f_common import ROOT, OUT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash, public_actor
from p5_context_pilot import prior_cases, sealed_run
from p5_path_evidence_pilot import review_inputs, source_hashes as path_hashes
from p5_replacement_rules import replacements
from p5_origin_iteration import LABELS
from p5_fixed_requests import validate
from p5_union_pilot import choose_review


OUTDIR=ROOT/'results/p5_origin_validation_v1'
RULE='margin>=0.15 proposes replacement; veto when a non-introduced origin class has p>=0.55 and margin>=0.15'
METHODS=('p3_kev','excerpt_review','path_original','path_margin','origin_veto')


def sources():
    names=(Path(__file__).name,'p5_origin_iteration.py','p5_fixed_requests.py','p5_replacement_rules.py')
    return {**path_hashes(),**{n:sha256_file(ROOT/'scripts'/n) for n in names}}


def veto(answer):
    probabilities=sorted(answer['probabilities'].values(),reverse=True)
    return answer['choice']!='introduced' and probabilities[0]>=.55 and probabilities[0]-probabilities[1]>=.15


def freeze():
    root=ROOT/'results/p5_origin_v1'
    plan=read_json(root/'dev_inputs/plan.json')
    status,raw=sealed_run(root/'dev_run')
    if status['plan_sha256']!=sha256_file(root/'dev_inputs/plan.json'): raise ValueError('origin archive mismatch')
    scored=list(read_jsonl(root/'dev_run/scored_predictions.jsonl'))
    if [r['trace_id'] for r in scored]!=list(raw): raise ValueError('incomplete development results')
    decisions=[]
    for case,row in zip(plan['cases'],scored,strict=True):
        response=raw[row['trace_id']]['response']
        reject=veto(response['answers']['error_origin']) if response else False
        method='p3_kev' if reject else 'margin_only'
        decisions.append(dict(trace_id=row['trace_id'],selected=row['methods'][method],veto=reject,
                              base_correct=row['methods']['p3_kev']['step_correct']))
    metrics=dict(n=len(decisions),step=sum(r['selected']['step_correct'] for r in decisions),
                 joint=sum(r['selected']['joint_correct'] for r in decisions),
                 harmed=sum(r['base_correct'] and not r['selected']['step_correct'] for r in decisions),
                 rescued=sum(not r['base_correct'] and r['selected']['step_correct'] for r in decisions))
    baseline=read_json(ROOT/'results/p5_replacement_rules_v1/dev/metrics.json')['metrics']
    allowed=all(metrics['step']>baseline[m]['step_correct'] and metrics['joint']>=baseline[m]['joint_correct']
                for m in ('p3_kev','excerpt_review','margin_only'))
    OUTDIR.mkdir(parents=True,exist_ok=False)
    write_json(OUTDIR/'freeze.json',dict(rule=RULE,source=sources(),dev_metrics=metrics,heldout_allowed=allowed,
                                       dev_prediction_sha256=status['prediction_sha256'],posthoc_development=True,
                                       protocol_hash=digest(frozen())))
    write_jsonl(OUTDIR/'dev_decisions.jsonl',decisions)
    print(json.dumps(dict(metrics=metrics,heldout_allowed=allowed)))


def prepare(split,output):
    lock=read_json(OUTDIR/'freeze.json')
    if not lock['heldout_allowed'] or lock['source']!=sources() or lock['protocol_hash']!=digest(frozen()):
        raise ValueError('development gate or frozen source mismatch')
    old,archived=prior_cases(split)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases,records=[],[]
    for case in old['cases']:
        row=archived[case['trace_id']]
        fixed={**case,'fixed_pools':row['candidate_pools'],'fixed_route':row['route']}
        base=row['response']['answers']['decisive_step']
        requests,details=review_inputs(fixed,base,encoder)
        records.append(dict(trace_id=case['trace_id'],headers=case['headers'],base_answer=base,
                            candidate_pool=row['candidate_pools']['union'],route=row['route']))
        for method in ('excerpt_review','path_review'):
            request=requests.get(method)
            key=case['trace_id']+'__'+method
            cases.append(dict(trace_id=key,request=request,request_sha256=body_hash(request) if request else None,
                              input_tokens=encoder.count_request(request) if request else 0))
    plan=dict(split=split,tag=old['tag'],checkpoint=old['checkpoint'],p3_protocol_hash=old['p3_protocol_hash'],
              source=sources(),budget=4096,cases=cases,records=records,rule=RULE,
              freeze_sha256=sha256_file(OUTDIR/'freeze.json'))
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'plan.json',plan)
    print(json.dumps(dict(split=split,n=len(records),calls=sum(bool(c['request']) for c in cases),sha256=sha256_file(output/'plan.json'))))


def prepare_origins(plan_path,run,output):
    plan=read_json(plan_path)
    validate(plan)
    status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:
        raise ValueError('review results differ')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    inputs={c['trace_id']:c for c in plan['cases']}
    cases=[]
    for record in plan['records']:
        key=record['trace_id']
        base=record['base_answer']['choice']
        request=None
        challenger=base
        budget_abstention=False
        call=rows[key+'__path_review']['response']
        if call:
            challenger=replacements(record['base_answer'],call['answers']['decisive_step'])[0]['margin_only']
            if challenger!=base:
                instruction=(f'Assess challenger step {challenger} relative to all its preceding observed inputs. '
                    f'The current attribution is {base}. Determine whether the challenger introduces a distinct '
                    'consequential error, merely carries forward an upstream error, actually corrects it, or has '
                    'insufficient evidence. Follow the observed dependency paths. Distinguish a correction of one '
                    'error followed by a different new error. Use only the supplied observations.')
                request=dict(model='kev-4b',state=inputs[key+'__path_review']['request']['state'],questions={
                    'error_origin':dict(type='choice',instructions=instruction,criteria=LABELS)})
                if encoder.count_request(request)>4096:
                    budget_abstention=True
                    request=None
        cases.append(dict(trace_id=key,request=request,request_sha256=body_hash(request) if request else None,
                          input_tokens=encoder.count_request(request) if request else 0,challenger=challenger,budget_abstention=budget_abstention))
    result={**plan,'cases':cases,'review_plan_sha256':status['plan_sha256'],'review_prediction_sha256':status['prediction_sha256']}
    result['source']={**plan['source'],Path(__file__).name:sha256_file(__file__)}
    result['budget_policy']='Keep base attribution when the unchanged origin evidence and question exceed 4096 tokens.'
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'plan.json',result)
    print(json.dumps(dict(calls=sum(bool(c['request']) for c in cases),sha256=sha256_file(output/'plan.json'))))


def score(review_plan,review_run,origin_plan,origin_run):
    plan=read_json(review_plan)
    origin=read_json(origin_plan)
    validate(plan);validate(origin)
    rs,rr=sealed_run(review_run)
    os,oo=sealed_run(origin_run)
    if (rs['plan_sha256']!=sha256_file(review_plan) or os['plan_sha256']!=sha256_file(origin_plan)
        or origin['review_prediction_sha256']!=rs['prediction_sha256'] or origin['review_plan_sha256']!=rs['plan_sha256']
        or list(rr)!=[c['trace_id'] for c in plan['cases']] or list(oo)!=[c['trace_id'] for c in origin['cases']]):
        raise ValueError('sealed source results differ')
    budget_cases={c['trace_id'] for c in origin['cases'] if c.get('budget_abstention')}
    pending=[]
    for record in plan['records']:
        key=record['trace_id'];base=record['base_answer']['choice']
        selected=dict.fromkeys(METHODS,base)
        judgment=None
        if record['route']=='review':
            selected['excerpt_review']=choose_review(base,rr[key+'__excerpt_review']['response']['answers']['decisive_step'])
            answer=rr[key+'__path_review']['response']['answers']['decisive_step']
            decisions,_=replacements(record['base_answer'],answer)
            selected['path_original']=decisions['original'];selected['path_margin']=decisions['margin_only']
            selected['origin_veto']=decisions['margin_only']
            if oo[key]['response']:
                judgment=oo[key]['response']['answers']['error_origin']
                if veto(judgment): selected['origin_veto']=base
        if key in budget_cases:
            selected['origin_veto']=base
        pending.append(dict(trace_id=key,selected=selected,judgment=judgment,budget_abstention=key in budget_cases))
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/plan['split']/'scored_predictions.jsonl')}
    scored=[]
    for record,row in zip(plan['records'],pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in record['headers']}
        results={}
        for method,step in row['selected'].items():
            pred=dict(pred_step_id=step,pred_agent_id=actors[step],valid_output=True)
            results[method]=dict(**pred,**score_pair(pred,labels[row['trace_id']]))
        scored.append(dict(**row,methods=results))
    metrics={}
    for method in METHODS:
        metrics[method]=dict(n=len(scored),step=sum(r['methods'][method]['step_correct'] for r in scored),
            joint=sum(r['methods'][method]['joint_correct'] for r in scored),
            replacements=sum(r['selected'][method]!=r['selected']['p3_kev'] for r in scored),
            wrong_replacements=sum(r['selected'][method]!=r['selected']['p3_kev'] and not r['methods'][method]['step_correct'] for r in scored),
            harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][method]['step_correct'] for r in scored),
            rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][method]['step_correct'] for r in scored))
    write_json(origin_run/'metrics.json',dict(split=plan['split'],metrics=metrics,rule=RULE,budget_abstentions=sorted(budget_cases)))
    write_jsonl(origin_run/'scored_predictions.jsonl',scored)
    print(json.dumps(dict(split=plan['split'],metrics=metrics),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('freeze','prepare','origins','score'))
    p.add_argument('--split',choices=('framework_holdout','ww_locked'))
    p.add_argument('--output',type=Path)
    p.add_argument('--plan',type=Path)
    p.add_argument('--run',type=Path)
    p.add_argument('--origin-plan',type=Path)
    p.add_argument('--origin-run',type=Path)
    a=p.parse_args()
    if a.phase=='freeze': freeze()
    elif a.phase=='prepare': prepare(a.split,a.output)
    elif a.phase=='origins': prepare_origins(a.plan,a.run,a.output)
    else: score(a.plan,a.run,a.origin_plan,a.origin_run)
