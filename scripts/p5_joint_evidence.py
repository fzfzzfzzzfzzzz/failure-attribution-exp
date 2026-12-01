"""Joint context completeness and observed violation certificates, fixed routing."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT, OUT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash, public_actor
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_pair_consistency import development_records
from p5_observation_pilot import clean
from p5_behavior_diagnostic import task_contract
from p5_graph import STATE_BOUNDARY
from p5_replacement_rules import replacements
from p5_origin_validation import veto, RULE
from p5_origin_iteration import LABELS


VARIANTS=('clean_body','contract_body','certificate')
BASELINES=('p3_kev','excerpt_review','origin_veto')
EXEC=ROOT/'results/p5_metamorphic_execution_v1'
RELATIONS={
    'spatial_scale':'Multiplying all distances by 2, while speeds stay fixed, must multiply optimal completion time by 2.',
    'resource_monotonicity':'Adding another freely controlled scarecrow cannot increase optimal completion time.',
    'first_teleport_lower_bound':'Before the first teleport the crow must wait at least min(a); reported 2*T must be at least 2*min(a).',
    'target_monotonicity':'Increasing the target distance cannot decrease optimal completion time.'}


def sources():
    return {name:sha256_file(ROOT/'scripts'/name) for name in (
        Path(__file__).name,'p5_fixed_requests.py','p5_pair_consistency.py','p5_observation_pilot.py',
        'p5_behavior_diagnostic.py','p5_replacement_rules.py','p5_origin_validation.py','p5_origin_iteration.py')}


def certificates():
    plan=read_json(EXEC/'inputs/plan.json');status=read_json(EXEC/'run/status.json')
    if (status['status']!='completed_program_execution' or status['own_live_children']
        or status['plan_sha256']!=sha256_file(EXEC/'inputs/plan.json')
        or status['prediction_sha256']!=sha256_file(EXEC/'run/observations.jsonl')):
        raise ValueError('unsealed execution evidence')
    actual={r['id']:r for r in read_jsonl(EXEC/'run/observations.jsonl')}
    grouped={}
    for job in plan['jobs']:
        row=actual[job['id']]
        if (row['code_sha256']!=job['code_sha256'] or row['input_sha256']!=job['input_sha256']
            or row['compilation']['returncode'] or row['runs'][0]['returncode']):
            raise ValueError('execution identity or success differs')
        values=list(map(int,row['runs'][0]['stdout'].split()))
        if len(values)!=4*len(plan['probes']):raise ValueError('incomplete execution output')
        grouped.setdefault(job['trace_id'],[]).append((job,values))
    out={}
    for trace,versions in grouped.items():
        first={}
        for probe in plan['probes']:
            i=probe['probe_id']
            for job,values in versions:
                b,s,e,f=values[4*i:4*i+4]
                tests={'first_teleport_lower_bound':b>=2*min(probe['base']['a']),
                       'spatial_scale':s==2*b,'resource_monotonicity':e<=b,'target_monotonicity':f>=b}
                for relation,passed in tests.items():
                    if not passed and relation not in first:first[relation]=probe
        blocks=['Actual runs of the recorded programs. Necessary relations follow from the stated task; no reference answer is supplied.']
        for relation,probe in sorted(first.items()):
            i=probe['probe_id'];which={'first_teleport_lower_bound':None,'spatial_scale':'scale2',
                                      'resource_monotonicity':'extra_resource','target_monotonicity':'farther_target'}[relation]
            text=RELATIONS[relation]+'\nInput '+json.dumps(probe['base'],separators=(',',':'))
            if which:text+='; transformed '+json.dumps(probe[which],separators=(',',':'))
            selected_index={None:None,'scale2':1,'extra_resource':2,'farther_target':3}[which]
            outputs={job['step_id']:[v[4*i]]+([v[4*i+selected_index]] if selected_index else []) for job,v in versions}
            text+='\nObserved stdout '+json.dumps(outputs,separators=(',',':'))
            blocks.append(text)
        blocks.append('A violation demonstrates faulty behavior, not its original author. An earlier non-executable plan remains untested by these runs.')
        out[trace]='\n\n'.join(blocks)
    return out


def prepare(output):
    parent,records=development_records()
    public=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')['cases']
    public+=read_json(ROOT/'results/p5_origin_validation_v1/remaining_dev_inputs/public_cases.json')
    public={c['trace_id']:c for c in public}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);certs=certificates()
    cases=[];audits=[]
    for record in records:
        old=record.pop('path_request');record['aliases']={v:v for v in VARIANTS}
        if not old:continue
        key=record['trace_id'];case=public[key]
        selected=set(re.findall(r'^(s\d+) \| Agent ',old['state'],re.M))
        prefix,tail=old['state'].split('Inferred producer-to-consumer dependencies.',1)
        tail='Inferred producer-to-consumer dependencies.'+tail
        old_task=prefix.split('\n\nObserved excerpts in execution order:',1)[0]
        full_task=case['request']['state'].split(STATE_BOUNDARY,1)[0].removeprefix('Task:\n')
        body=[];step_audit=[]
        for h,raw in zip(case['headers'],case['raw_steps'],strict=True):
            if h['step_id'] not in selected:continue
            text=clean(raw['text'])
            for call in raw['calls']:
                args=', '.join(f'{k}={v}' for k,v in sorted(call['args'].items()))
                text+=f"\nObserved tool call: {call['name']}({args})"
            body.append(f"{h['step_id']} | Agent {h['agent_id'] or 'environment'}\n{text}")
            step_audit.append(dict(step_id=h['step_id'],clean_tokens=len(encoder.ids(text)),full=True))
        states={'clean_body':old_task,'contract_body':'Task:\n'+task_contract(full_task)}
        states={k:'\n\n'.join([v,'Observed excerpts in execution order:',*body,tail]) for k,v in states.items()}
        if key in certs:states['certificate']=states['contract_body']+'\n\n'+certs[key]
        else:record['aliases']['certificate']='contract_body'
        for variant,state in states.items():
            request={**old,'state':state};tokens=encoder.count_request(request)
            if tokens>4096:raise ValueError(f'complete input does not fit: {key} {variant} {tokens}')
            if request['state'].split('Inferred producer-to-consumer dependencies.',1)[1].split('\n\nActual runs',1)[0]!=tail.split('Inferred producer-to-consumer dependencies.',1)[1]:
                raise ValueError('original path evidence changed')
            cases.append(dict(trace_id=key+'__'+variant,parent_id=key,variant=variant,request=request,
                              request_sha256=body_hash(request),input_tokens=tokens))
        audits.append(dict(trace_id=key,steps=step_audit,path_sha256=digest(tail),
                           task_contract_tokens=len(encoder.ids(task_contract(full_task))),certificate=key in certs))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),
              source=sources(),budget=4096,cases=cases,records=records,primary='certificate',rule=RULE,
              execution_plan_sha256=sha256_file(EXEC/'inputs/plan.json'),
              execution_prediction_sha256=sha256_file(EXEC/'run/observations.jsonl'),
              baseline_scored_sha256=sha256_file(ROOT/'results/p5_origin_validation_v1/full_dev_audit/scored_predictions.jsonl'))
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan);write_json(output/'audit.json',audits)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def sealed(path,run):
    plan=read_json(path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:
        raise ValueError('sealed stage mismatch')
    return plan,status,rows


def origins(path,run,output):
    plan,status,rows=sealed(path,run);records={r['trace_id']:r for r in plan['records']}
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];fallback=[]
    for case in plan['cases']:
        record=records[case['parent_id']];base=record['base_answer']['choice']
        choice=replacements(record['base_answer'],rows[case['trace_id']]['response']['answers']['decisive_step'])[0]['margin_only']
        if choice==base:continue
        instructions=(f'Assess challenger step {choice} relative to all its preceding observed inputs. '
            f'The current attribution is {base}. Determine whether the challenger introduces a distinct '
            'consequential error, merely carries forward an upstream error, actually corrects it, or has '
            'insufficient evidence. Follow the observed dependency paths. Distinguish a correction of one '
            'error followed by a different new error. Use only the supplied observations.')
        request=dict(model='kev-4b',state=case['request']['state'],questions={'error_origin':dict(type='choice',instructions=instructions,criteria=LABELS)})
        tokens=encoder.count_request(request)
        if tokens>4096:
            fallback.append(dict(trace_id=case['trace_id'],tokens=tokens,action='keep_base'));continue
        cases.append(dict(trace_id=case['trace_id'],request=request,request_sha256=body_hash(request),input_tokens=tokens))
    result={**plan,'cases':cases,'review_plan_sha256':sha256_file(path),'review_prediction_sha256':status['prediction_sha256'],
            'budget_fallback':fallback}
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',result)
    print(json.dumps(dict(calls=len(cases),fallback=fallback,sha256=sha256_file(output/'plan.json'))))


def score(path,run,origin_path,origin_run,output):
    plan,status,rows=sealed(path,run);origin,os,oo=sealed(origin_path,origin_run)
    if origin['review_plan_sha256']!=status['plan_sha256'] or origin['review_prediction_sha256']!=status['prediction_sha256']:
        raise ValueError('stage dependencies differ')
    fallback={r['trace_id'] for r in origin['budget_fallback']};pending=[]
    for record in plan['records']:
        base=record['base_answer']['choice'];selections={};latency={};raw={}
        for variant in VARIANTS:
            key=record['trace_id']+'__'+record['aliases'][variant]
            selected=base;latency[variant]=0;raw[variant]=None
            if key in rows:
                answer=rows[key]['response']['answers']['decisive_step'];raw[variant]=answer['choice']
                selected=replacements(record['base_answer'],answer)[0]['margin_only'];latency[variant]=rows[key]['latency_ms']
                if selected!=base:
                    if key in fallback:selected=base
                    elif key not in oo:raise ValueError('origin judgment missing')
                    else:
                        latency[variant]+=oo[key]['latency_ms']
                        if veto(oo[key]['response']['answers']['error_origin']):selected=base
            selections[variant]=selected
        pending.append(dict(trace_id=record['trace_id'],route=record['route'],cohort=record['cohort'],
                            selected=selections,raw_top=raw,added_latency_ms=latency))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    baseline_path=ROOT/'results/p5_origin_validation_v1/full_dev_audit/scored_predictions.jsonl'
    if sha256_file(baseline_path)!=plan['baseline_scored_sha256']:raise ValueError('baseline differs')
    baseline={r['trace_id']:r for r in read_jsonl(baseline_path)}
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev/scored_predictions.jsonl')}
    scored=[]
    for record,row in zip(plan['records'],pending,strict=True):
        key=row['trace_id'];actors={h['step_id']:public_actor(h['agent_id']) for h in record['headers']}
        selections={**{m:baseline[key]['selected'][m] for m in BASELINES},**row['selected']}
        methods={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[key]) for m,s in selections.items()}
        scored.append({**row,'selected':selections,'methods':methods})
    def aggregate(rs):
        return {m:dict(n=len(rs),step=sum(r['methods'][m]['step_correct'] for r in rs),
            joint=sum(r['methods'][m]['joint_correct'] for r in rs),
            replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in rs),
            wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in rs),
            harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in rs),
            rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in rs)) for m in (*BASELINES,*VARIANTS)}
    metrics=aggregate(scored)
    report=dict(metrics=metrics,heldout_allowed=all(metrics['certificate']['step']>metrics[m]['step'] and metrics['certificate']['joint']>=metrics[m]['joint'] for m in BASELINES),
                source=sources(),actual_calls=len(rows)+len(oo),
                runtime={m:dict(mean_added_ms=sum(r['added_latency_ms'][m] for r in scored)/len(scored)) for m in VARIANTS},
                cohorts={c:aggregate([r for r in scored if r['cohort']==c]) for c in ('original24','remaining116')})
    write_jsonl(output/'scored_predictions.jsonl',scored);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','origins','score'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path)
    p.add_argument('--origin-plan',type=Path);p.add_argument('--origin-run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    elif a.phase=='origins':origins(a.plan,a.run,a.output)
    else:score(a.plan,a.run,a.origin_plan,a.origin_run,a.output)
