"""Factorial canonical-rendering and native-instruction distribution control."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT,OUT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash,public_actor
from p5_pair_consistency import development_records
from p5_replacement_rules import replacements
from p5_origin_validation import veto,RULE
from p5_origin_iteration import LABELS
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate


VARIANTS=('original','canonical_header','canonical_instruction','canonical_both')
BASELINES=('p3_kev','excerpt_review','origin_veto')


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_pair_consistency.py',
        'p5_fixed_requests.py','p5_replacement_rules.py','p5_origin_validation.py','p5_origin_iteration.py')}


def prepare(output):
    parent,records=development_records()
    public=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')['cases']
    public+=read_json(ROOT/'results/p5_origin_validation_v1/remaining_dev_inputs/public_cases.json')
    originals={c['trace_id']:c['request'] for c in public}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[]
    for record in records:
        old=record.pop('path_request');record['state_sha256']=digest(old['state']) if old else None
        if not old:continue
        q=old['questions']['decisive_step'];state=old['state']
        boundary='Observed excerpts in execution order:'
        if state.count(boundary)!=1:raise ValueError('ambiguous trajectory boundary')
        converted=state.replace(boundary,'Failed execution, in chronological order:',1)
        visible=list(re.finditer(r'^(s\d+) \| Agent ([^\n]+)\n',state,re.M))
        headers={h['step_id']:h for h in record['headers']}
        for match in visible:
            key,actor=match[1],match[2]
            marker=match[0]
            if converted.count(marker)!=1:raise ValueError('ambiguous step marker')
            converted=converted.replace(marker,f"{key} | Agent {actor} | {headers[key]['kind']}\n[output]\n",1)
        native=originals[record['trace_id']]['questions']['decisive_step']['instructions']
        for variant in VARIANTS:
            rendered=converted if variant in ('canonical_header','canonical_both') else state
            instructions=native if variant in ('canonical_instruction','canonical_both') else q['instructions']
            request={**old,'state':rendered,'questions':{'decisive_step':{**q,'instructions':instructions}}}
            tokens=encoder.count_request(request)
            if tokens>4096 or request['questions']['decisive_step']['criteria']!=q['criteria']:
                raise ValueError('budget or candidate content changed')
            cases.append(dict(trace_id=record['trace_id']+'__'+variant,parent_id=record['trace_id'],variant=variant,
                              request=request,request_sha256=body_hash(request),input_tokens=tokens))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),
              source=sources(),budget=4096,cases=cases,records=records,rule=RULE,primary='canonical_both',
              baseline_scored_sha256=sha256_file(ROOT/'results/p5_origin_validation_v1/full_dev_audit/scored_predictions.jsonl'))
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def origins(plan_path,run,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('review changed')
    records={r['trace_id']:r for r in plan['records']};encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[]
    for old in plan['cases']:
        record=records[old['parent_id']];base=record['base_answer']['choice']
        chosen=replacements(record['base_answer'],rows[old['trace_id']]['response']['answers']['decisive_step'])[0]['margin_only']
        if chosen==base:continue
        instruction=(f'Assess challenger step {chosen} relative to all its preceding observed inputs. '
                    f'The current attribution is {base}. Determine whether the challenger introduces a distinct '
                    'consequential error, merely carries forward an upstream error, actually corrects it, or has '
                    'insufficient evidence. Follow the observed dependency paths. Distinguish a correction of one '
                    'error followed by a different new error. Use only the supplied observations.')
        request=dict(model='kev-4b',state=old['request']['state'],questions={
            'error_origin':dict(type='choice',instructions=instruction,criteria=LABELS)})
        tokens=encoder.count_request(request)
        if tokens>4096:raise ValueError('origin exceeds budget')
        cases.append(dict(trace_id=old['trace_id'],parent_id=old['parent_id'],variant=old['variant'],challenger=chosen,
                          request=request,request_sha256=body_hash(request),input_tokens=tokens))
    result={**plan,'cases':cases,'review_plan_sha256':sha256_file(plan_path),'review_prediction_sha256':status['prediction_sha256']}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',result)
    print(json.dumps(dict(calls=len(cases),sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,origin_plan,origin_run):
    plan=read_json(plan_path);origin=read_json(origin_plan);validate(plan);validate(origin)
    rs,rr=sealed_run(run);os,oo=sealed_run(origin_run)
    if (rs['plan_sha256']!=sha256_file(plan_path) or os['plan_sha256']!=sha256_file(origin_plan)
        or origin['review_plan_sha256']!=rs['plan_sha256'] or origin['review_prediction_sha256']!=rs['prediction_sha256']
        or list(rr)!=[c['trace_id'] for c in plan['cases']] or list(oo)!=[c['trace_id'] for c in origin['cases']]):
        raise ValueError('frozen stage outputs differ')
    pending=[]
    for record in plan['records']:
        base=record['base_answer']['choice'];selected={};raw_top={};latency={}
        for variant in VARIANTS:
            key=record['trace_id']+'__'+variant;choice=base;raw_top[variant]=None
            latency[variant]=0
            if key in rr:
                answer=rr[key]['response']['answers']['decisive_step'];raw_top[variant]=answer['choice']
                choice=replacements(record['base_answer'],answer)[0]['margin_only']
                latency[variant]+=rr[key]['latency_ms']
                if choice!=base and key not in oo:raise ValueError('required origin judgment missing')
            if key in oo:
                latency[variant]+=oo[key]['latency_ms']
                if veto(oo[key]['response']['answers']['error_origin']):choice=base
            selected[variant]=choice
        pending.append(dict(trace_id=record['trace_id'],cohort=record['cohort'],route=record['route'],
                            selected=selected,raw_top=raw_top,added_latency_ms=latency))
    write_jsonl(origin_run/'decisions.jsonl',pending)
    path=ROOT/'results/p5_origin_validation_v1/full_dev_audit/scored_predictions.jsonl'
    if sha256_file(path)!=plan['baseline_scored_sha256']:raise ValueError('baseline scores changed')
    baseline={r['trace_id']:r for r in read_jsonl(path)}
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev/scored_predictions.jsonl')}
    scored=[]
    for record,row in zip(plan['records'],pending,strict=True):
        key=row['trace_id'];actors={h['step_id']:public_actor(h['agent_id']) for h in record['headers']}
        selections={**{m:baseline[key]['selected'][m] for m in BASELINES},**row['selected']}
        methods={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[key]) for m,s in selections.items()}
        scored.append({**row,'selected':selections,'methods':methods,
                       'raw_top_correct':{m:s in labels[key]['gold_step_ids'] if s else None for m,s in row['raw_top'].items()}})
    def aggregate(rows):
        return {m:dict(n=len(rows),step=sum(r['methods'][m]['step_correct'] for r in rows),
            joint=sum(r['methods'][m]['joint_correct'] for r in rows),
            replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in rows),
            wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in rows),
            harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in rows),
            rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in rows)) for m in (*BASELINES,*VARIANTS)}
    metrics=aggregate(scored)
    report=dict(metrics=metrics,primary='canonical_both',heldout_allowed=all(metrics['canonical_both']['step']>metrics[m]['step'] and metrics['canonical_both']['joint']>=metrics[m]['joint'] for m in BASELINES),
                source=sources(),raw_top_correct={m:sum(r['raw_top_correct'][m] is True for r in scored) for m in VARIANTS},
                runtime={m:dict(mean_added_ms=sum(r['added_latency_ms'][m] for r in scored)/len(scored),
                               actual_calls=sum(c['variant']==m for c in plan['cases']+origin['cases'])) for m in VARIANTS},
                cohorts={k:aggregate([r for r in scored if r['cohort']==k]) for k in sorted({r['cohort'] for r in scored})})
    write_jsonl(origin_run/'scored_predictions.jsonl',scored);write_json(origin_run/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','origins','score'))
    p.add_argument('--output',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path)
    p.add_argument('--origin-plan',type=Path);p.add_argument('--origin-run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='origins':origins(a.plan,a.run,a.output)
    else:score(a.plan,a.run,a.origin_plan,a.origin_run)
