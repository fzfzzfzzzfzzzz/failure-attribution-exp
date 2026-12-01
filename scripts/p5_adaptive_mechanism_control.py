"""Prepare and score actual full/adaptive paired execution, not fresh accuracy confirmation."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run

PARENT=ROOT/'results/p5_selective_confirmation_v1'
GUARD=ROOT/'results/p5_visibility_query_control_v1'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_adaptive_mechanism_run.py',
        'p5_explicit_unobserved_guard.py','p5_query_synergy_control.py','p5_selective_fact_queries.py',
        'p5_repair_chain_dp.py','p5_operation_frame_control.py','p5_operation_span_parser.py')}


def prepare(root):
    gate=read_json(GUARD/'comparison/metrics.json')
    if not gate['actual_adaptive_execution_allowed']:raise ValueError('offline execution gate failed')
    old=read_json(PARENT/'inputs/plan.json');validate(old)
    public=read_json(PARENT/'public_fixture.json')
    records=[dict(trace_id=r['trace_id'],family=r['family'],length=4,fields=r['fields']) for r in public]
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    plan={**old,'source':{**old['source'],**sources()},'records':records,
        'scope':'Interleaved full versus adaptive actual System One calls with identical public requests, schemas and guard. Each arm starts with a fresh root request; no answer cache across arms. Same observed32 used only for runtime parity/cost, not new accuracy confirmation.'}
    write_json(root/'inputs/plan.json',plan)
    parents=[PARENT/'inputs/plan.json',PARENT/'public_fixture.json',PARENT/'local_labels.json',
        GUARD/'freeze.json',GUARD/'seal.json',GUARD/'decisions.jsonl',GUARD/'comparison/metrics.json']
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        plan_sha256=sha256_file(root/'inputs/plan.json'),purpose=plan['scope'],
        preregistered_checks='All32 complete in both arms, same per-call request hashes/tokens/checkpoint, model isolation, owned-process cleanup. Compare exact adaptive decisions/query sequence with sealed I113 replay, paired repeated outputs, full/adaptive root correctness, measured per-episode wall time, call count and peak VRAM. Report mismatches rather than forcing replay results. No heldout authorization.'))
    print(json.dumps(dict(episodes=len(records),arms=2,plan_sha256=sha256_file(root/'inputs/plan.json'),freeze_sha256=sha256_file(root/'freeze.json'),uploaded_labels=False)))


def score(root,output):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json');validate(plan)
    if f['source']!=sources() or f['plan_sha256']!=sha256_file(root/'inputs/plan.json'):raise ValueError('source/plan changed')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent changed')
    status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=f['plan_sha256'] or list(raw)!=[r['trace_id'] for r in plan['records']]:raise ValueError('complete paired run required')
    expected={r['trace_id']:r for r in read_jsonl(GUARD/'decisions.jsonl') if r['group']=='confirm'}
    cases={c['trace_id']:c for c in plan['cases']};parity=[];repeats=[]
    for key,r in raw.items():
        if set(r['arms'])!={'full','adaptive'}:raise ValueError('missing arm')
        adaptive=r['arms']['adaptive'];ex=expected[key]['result']
        transcript=lambda rows:[(q['kind'],q['property'],q['step_id'],q['answer']) for q in rows]
        parity.append(dict(trace_id=key,choice_equal=adaptive['choice']==ex['choice'],queries_equal=transcript(adaptive['inference']['queries'])==transcript(ex['queries']),model_calls_equal=adaptive['actual_model_calls']==ex['model_calls']))
        full={c['case_id']:c for c in r['arms']['full']['calls']}
        for arm,a in r['arms'].items():
            if a['actual_model_calls']!=sum(c['response'] is not None for c in a['calls']):raise ValueError('call count differs')
            for c in a['calls']:
                case=cases[c['case_id']]
                if c['request_sha256']!=case['request_sha256']:raise ValueError('request hash differs')
                if c['response'] and c['response']['usage']['input_tokens']!=case['input_tokens']:raise ValueError('tokens differ')
        for c in adaptive['calls']:
            other=full[c['case_id']]
            if c['response'] and other['response']:
                repeats.append(dict(trace_id=key,case_id=c['case_id'],answers_equal=c['response']['answers']==other['response']['answers']))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'runtime_parity.jsonl',parity);write_jsonl(output/'paired_output_parity.jsonl',repeats)
    write_json(output/'seal.json',dict(prediction_sha256=status['prediction_sha256'],labels_read=False))
    labels=read_json(PARENT/'local_labels.json');scored=[{**r,'label':labels[key]['source']} for key,r in raw.items()];metrics={}
    for arm in ('full','adaptive'):
        values=sorted(r['arms'][arm]['wall_ms'] for r in scored)
        metrics[arm]=dict(n=len(scored),correct=sum(r['arms'][arm]['choice']==r['label'] for r in scored),
            actual_model_calls=sum(r['arms'][arm]['actual_model_calls'] for r in scored),
            mean_wall_ms=sum(values)/len(values),median_wall_ms=(values[15]+values[16])/2,p95_wall_ms=values[30],
            mean_http_sum_ms=sum(r['arms'][arm]['model_http_sum_ms'] for r in scored)/len(scored),
            peak_allocated_mib=max(r['arms'][arm]['peak_allocated_mib'] for r in scored))
    report=dict(metrics=metrics,actual_model_calls=status['actual_model_calls'],warmup_excluded=1,
        parity=dict(episodes=len(parity),choice_mismatches=sum(not r['choice_equal'] for r in parity),query_mismatches=sum(not r['queries_equal'] for r in parity),call_count_mismatches=sum(not r['model_calls_equal'] for r in parity),repeated_calls=len(repeats),repeated_answer_mismatches=sum(not r['answers_equal'] for r in repeats)),
        adaptive_regressions=sum(r['arms']['full']['choice']==r['label'] and r['arms']['adaptive']['choice']!=r['label'] for r in scored),
        mean_wall_ratio=metrics['adaptive']['mean_wall_ms']/metrics['full']['mean_wall_ms'],heldout_allowed=False,purpose=f['purpose'])
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
