"""Frozen-path dispatch goal alignment, combined with independently verified diagnoses."""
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
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_task_fidelity import CRITERIA,INSTRUCTION
from p5_evidence_sensitivity import historical


METHODS=('p3_kev','excerpt_review','minimal_diagnosis','goal_preservation','combined','first_dispatch_combined')


def eligibility(state):
    edges=[(a,b,k) for a,b,k in re.findall(r'^(s\d+) -> (s\d+): (.*)$',state,re.M)
           if 'round dispatch' in k or 'addressed reply' in k]
    sources=sorted({a for a,b,k in edges})
    visible=set(re.findall(r'(?m)^(s\d+) \| Agent [^\n]+\n',state))
    return dict(edges=edges,sources=sources,missing=sorted(set(sources)-visible))


def select_goal(info,answers,candidates):
    if info['missing'] or not info['sources']:return None
    if set(answers)!=set(info['sources']):raise ValueError('required observation absent')
    changed=[]
    for node,a in answers.items():
        ps=sorted(a['probabilities'].values(),reverse=True)
        if a['choice']=='unclear' or ps[0]<.55 or ps[0]-ps[1]<.15:return None
        if a['choice']=='changed':changed.append(node)
    return changed[0] if len(changed)==1 and changed[0] in candidates else None


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_task_fidelity.py','p5_fixed_requests.py','p5_evidence_sensitivity.py','p5_minimal_diagnosis.py')}


def prepare(output):
    gate=ROOT/'results/p5_task_fidelity_v1/comparison/metrics.json'
    if not read_json(gate)['development_extension_allowed']:raise ValueError('mechanism gate failed')
    symbolic=ROOT/'results/p5_minimal_diagnosis_v1/development/decisions.jsonl'
    evidence={r['trace_id']:r for r in read_jsonl(symbolic)}
    parent,records=development_records();prior,prior_hashes=historical()
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[]
    for r in records:
        key=r['trace_id'];request=r.pop('path_request');r['symbolic_choice']=evidence[key]['selected']['minimal_diagnosis'];r['excerpt_choice']=prior[key]['excerpt']
        r['eligibility']=eligibility(request['state']) if request else dict(edges=[],sources=[],missing=[])
        if not request:continue
        for step in r['eligibility']['sources']:
            if step in r['eligibility']['missing']:continue
            instruction=(INSTRUCTION+f' The original task is at the start of the record. Assess the delegated request at {step}. '
                'Other steps provide context, but classify this request only. If this step does not contain an identifiable delegated request, choose unclear.')
            req={**request,'questions':{'fidelity':dict(type='choice',instructions=instruction,criteria=CRITERIA)}}
            tokens=encoder.count_request(req)
            if tokens>4096:raise ValueError('budget exceeded')
            cases.append(dict(trace_id=key+'__'+step,parent_id=key,step_id=step,request=req,request_sha256=body_hash(req),input_tokens=tokens))
    plan=dict(split='dev',tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),source=sources(),budget=4096,
        cases=cases,records=records,mechanism_gate_sha256=sha256_file(gate),symbolic_predictions_sha256=sha256_file(symbolic),
        public_parent_artifacts=prior_hashes,scope='Fixed state, paths, pool and routing. Task-goal evidence is not a complete causal proof.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(calls=len(cases),max_tokens=max(c['input_tokens'] for c in cases),
        missing=[dict(trace_id=r['trace_id'],steps=r['eligibility']['missing']) for r in records if r['eligibility']['missing']],sha256=sha256_file(output/'plan.json'))))


def score(plan_path,run,output):
    plan=read_json(plan_path);validate(plan);status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:raise ValueError('sealed output differs')
    symbolic=ROOT/'results/p5_minimal_diagnosis_v1/development/decisions.jsonl'
    if sha256_file(symbolic)!=plan['symbolic_predictions_sha256']:raise ValueError('symbolic predictions changed')
    pending=[]
    for r in plan['records']:
        key=r['trace_id'];base=r['base_answer']['choice'];info=r['eligibility']
        answers={c['step_id']:rows[c['trace_id']]['response']['answers']['fidelity'] for c in plan['cases'] if c['parent_id']==key}
        proposed=select_goal(info,answers,r['pool']);verified=r['symbolic_choice']
        combined=verified if verified!=base else (proposed or base)
        if verified!=base and proposed and proposed!=verified:combined=base
        first=info['sources'][0] if info['sources'] else None
        first_choice=first if first in r['pool'] and not info['missing'] else base
        heuristic=verified if verified!=base else first_choice
        if verified!=base and first_choice!=base and first_choice!=verified:heuristic=base
        selected=dict(p3_kev=base,excerpt_review=r['excerpt_choice'],minimal_diagnosis=verified,
            goal_preservation=proposed or base,combined=combined,first_dispatch_combined=heuristic)
        pending.append(dict(trace_id=key,cohort=r['cohort'],selected=selected,proposed=proposed,answers=answers,eligibility=info,
            new_latency_ms=sum(rows[c['trace_id']]['latency_ms'] for c in plan['cases'] if c['parent_id']==key)))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev/scored_predictions.jsonl')};records={r['trace_id']:r for r in plan['records']};scored=[]
    for row in pending:
        actors={h['step_id']:public_actor(h['agent_id']) for h in records[row['trace_id']]['headers']}
        methods={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[row['trace_id']]) for m,s in row['selected'].items()}
        scored.append({**row,'methods':methods})
    def aggregate(rr):
        return {m:dict(n=len(rr),step=sum(r['methods'][m]['step_correct'] for r in rr),joint=sum(r['methods'][m]['joint_correct'] for r in rr),
            replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in rr),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in rr),
            harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in rr),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in rr)) for m in METHODS}
    metrics=aggregate(scored);baselines=('p3_kev','excerpt_review','minimal_diagnosis','first_dispatch_combined')
    report=dict(metrics=metrics,heldout_allowed=all(metrics['combined']['step']>metrics[m]['step'] and metrics['combined']['joint']>=metrics[m]['joint'] for m in baselines),
        source=sources(),cohorts={k:aggregate([r for r in scored if r['cohort']==k]) for k in ('original24','remaining116')},
        runtime=dict(new_model_calls=len(rows),mean_added_ms=sum(r['new_latency_ms'] for r in pending)/len(pending),
            peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values()),
            total_input_tokens=sum(c['input_tokens'] for c in plan['cases']),scope='New goal-alignment calls; symbolic witnesses reused, their construction is additional cost.'))
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.run,a.output)
