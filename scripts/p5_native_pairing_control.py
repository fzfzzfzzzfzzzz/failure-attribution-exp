"""Prepare/audit/score the frozen native batching control; never infer GPU timings."""
import argparse
import copy
import json
from pathlib import Path
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_context_pilot import sealed_run
from p5_explicit_unobserved_guard import unobserved
from p5_operation_span_parser import current_body
from p5_native_pairing import ARMS,pack,arm_order,validate_answers
from p5_native_pairing_run import episode

PARENT=ROOT/'results/p5_adaptive_execution_v1'
LABELS=ROOT/'results/p5_selective_confirmation_v1/local_labels.json'


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,
        'p5_native_pairing.py','p5_native_pairing_run.py')}


def prepare(root):
    old=read_json(PARENT/'inputs/plan.json');validate(old)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases=[];grouped={}
    for original in old['cases']:
        c=copy.deepcopy(original)
        c['availability_guard']=unobserved(current_body(c['request']['state'],c['step_id'])) if c['kind']=='value' else None
        cases.append(c)
        if c['request'] and not c['availability_guard']:
            grouped.setdefault((c['parent_id'],c['request']['state']),[]).append(c)
    bundles=[]
    for i,cc in enumerate(grouped.values()):
        if len(cc)>2:raise ValueError('unregistered group larger than pair')
        bundles.append(dict(bundle_id=f'b{i:04d}',**pack(cc,encoder,old['budget'])))
    plan={**old,'cases':cases,'source':{**old['source'],**sources()},'bundles':bundles,'arms':list(ARMS),
        'scope':'2x2 full/adaptive reading by single/paired native questions on the SAME observed32 mechanisms. Original request branches are byte-identical; pack only equal states within an episode, without cross-episode/arm reuse. Paired adaptive may prefetch unused questions, all charged. The existing four-step schema, public guard, candidate order, 4096 total-input cap, P3 checkpoint and selection algorithm stay fixed. No real-benchmark accuracy claim.'}
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir();write_json(root/'inputs/plan.json',plan)
    parents=[PARENT/'inputs/plan.json',PARENT/'run/status.json',PARENT/'run/predictions.jsonl',LABELS]
    freeze=dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        plan_sha256=sha256_file(root/'inputs/plan.json'),purpose=plan['scope'],
        checks='Balanced four-arm order; all32 complete; preserve branch/state/option token content; validate ALL returned questions; record exact and max probability differences, query-sequence/choice parity, actual HTTP calls AND scored questions including unused prefetch, end-to-end wall mean/median/p95 and peak VRAM. No invented speedup if not run. No heldout authorization. Existing I114 55.96% saving is against single-question full reading only; compare stronger full_paired control directly in this same run.',
        benchmark_heldout_allowed=False)
    write_json(root/'freeze.json',freeze)
    print(json.dumps(dict(episodes=len(plan['records']),arms=4,bundles=len(bundles),pairs=sum(len(b['case_ids'])==2 for b in bundles),
        maximum_packed_tokens=max(b['input_tokens'] for b in bundles),plan_sha256=freeze['plan_sha256'],freeze_sha256=sha256_file(root/'freeze.json'))))


def verify(root):
    f=read_json(root/'freeze.json');plan=read_json(root/'inputs/plan.json');validate(plan)
    if f['source']!=sources() or f['plan_sha256']!=sha256_file(root/'inputs/plan.json'):raise ValueError('source/plan differs')
    for p,h in f['parents'].items():
        if sha256_file(ROOT/p)!=h:raise ValueError('parent differs')
    return f,plan


def cpu_audit(root,output):
    f,plan=verify(root);_,old=sealed_run(PARENT/'run')
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases={c['trace_id']:c for c in plan['cases']}
    byrequest={};bybranch={}
    for r in old.values():
        for c in r['arms']['full']['calls']:
            if c['response']:
                request=cases[c['case_id']]['request'];qid=next(iter(request['questions']))
                byrequest[c['request_sha256']]=c['response']
                bybranch[(request['state'],qid,json.dumps(request['questions'][qid],sort_keys=True))]=c['response']
    class ReplayClient:
        def predict(self,request):
            # This mocks only response transport with already-sealed answers. It
            # cannot demonstrate actual native batched numerical equivalence.
            answers={};template=None
            for qid,q in request['questions'].items():
                template=bybranch[(request['state'],qid,json.dumps(q,sort_keys=True))]
                answers[qid]=copy.deepcopy(template['answers'][qid])
            response=copy.deepcopy(template);response['answers']=answers
            response['usage']['input_tokens']=encoder.count_request(request)
            return response
    rows=[]
    for record in plan['records']:
        key=record['trace_id'];aa={a:episode(plan,record,a,ReplayClient()) for a in ARMS}
        for a in ARMS:
            reference=old[key]['arms']['adaptive' if a.startswith('adaptive_') else 'full']
            if aa[a]['choice']!=reference['choice']:raise ValueError('replayed choice differs')
            if a.startswith('adaptive_') and aa[a]['inference']['queries']!=reference['inference']['queries']:
                raise ValueError('replayed adaptive query sequence differs')
        rows.append(dict(trace_id=key,choices={a:aa[a]['choice'] for a in ARMS},
            simulated_http_requests={a:aa[a]['actual_model_calls'] for a in ARMS},
            simulated_scored_questions={a:aa[a]['actual_scored_questions'] for a in ARMS},
            simulated_unused_prefetch={a:len(aa[a]['unused_prefetched_questions']) for a in ARMS}))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'replay_checks.jsonl',rows)
    report=dict(plan_sha256=f['plan_sha256'],episodes=len(rows),arms=4,choice_and_adaptive_query_parity=True,
        simulated_http_requests={a:sum(r['simulated_http_requests'][a] for r in rows) for a in ARMS},
        simulated_scored_questions={a:sum(r['simulated_scored_questions'][a] for r in rows) for a in ARMS},
        simulated_unused_prefetch={a:sum(r['simulated_unused_prefetch'][a] for r in rows) for a in ARMS},
        new_model_calls=0,labels_read=False,actual_gpu_batched_equivalence_tested=False,
        scope='CPU mock validates packing, guard exclusion, billing and unchanged adaptive logical query sequence when given identical answers. It does NOT test GPU numerical parity, GPU speed, memory, or new accuracy.')
    write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


def score(root,output):
    f,plan=verify(root);status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=f['plan_sha256'] or list(raw)!=[r['trace_id'] for r in plan['records']]:raise ValueError('complete run required')
    cases={c['trace_id']:c for c in plan['cases']};bundles={b['request_sha256']:b for b in plan['bundles']};pairs=[];parity=[]
    for i,(key,r) in enumerate(raw.items()):
        if set(r['arms'])!=set(ARMS) or r['arm_order']!=list(arm_order(i)):raise ValueError('arm order/completeness differs')
        allanswers={}
        for arm,a in r['arms'].items():
            if a['actual_model_calls']!=len(a['calls']):raise ValueError('wrong call accounting')
            answers={}
            for call in a['calls']:
                ids=call['case_ids']
                if arm.endswith('_paired'):
                    req=bundles[call['request_sha256']]
                    if req['case_ids']!=ids:raise ValueError('packed branch list differs')
                else:
                    if len(ids)!=1:raise ValueError('single request unexpectedly packed')
                    req=cases[ids[0]]
                if call['request_sha256']!=req['request_sha256'] or call['response']['usage']['input_tokens']!=req['input_tokens']:raise ValueError('request/tokens changed')
                validate_answers(req['request'],call['response'])
                for cid in ids:
                    if cid in answers or cases[cid]['availability_guard'] or cases[cid]['request'] is None:raise ValueError('repeated/guarded call')
                    qid=next(iter(cases[cid]['request']['questions']));answers[cid]=call['response']['answers'][qid]
            if len(answers)!=a['actual_scored_questions']:raise ValueError('wrong question accounting')
            allanswers[arm]=answers
        for arm in ARMS[1:]:
            for cid,a in allanswers[arm].items():
                b=allanswers['full_single'][cid]
                pairs.append(dict(trace_id=key,arm=arm,case_id=cid,answer_equal=a==b,choice_equal=a['choice']==b['choice'],
                    maximum_probability_difference=max(abs(a['probabilities'][k]-b['probabilities'][k]) for k in a['probabilities'])))
        parity.append(dict(trace_id=key,full_choice_equal=r['arms']['full_single']['choice']==r['arms']['full_paired']['choice'],
            adaptive_choice_equal=r['arms']['adaptive_single']['choice']==r['arms']['adaptive_paired']['choice'],
            adaptive_queries_equal=r['arms']['adaptive_single']['inference']['queries']==r['arms']['adaptive_paired']['inference']['queries']))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'paired_answers.jsonl',pairs);write_jsonl(output/'runtime_parity.jsonl',parity)
    write_json(output/'seal.json',dict(prediction_sha256=status['prediction_sha256'],labels_read=False))
    labels=read_json(LABELS);rows=[{**r,'label':labels[k]['source']} for k,r in raw.items()];metrics={}
    for arm in ARMS:
        tt=sorted(r['arms'][arm]['wall_ms'] for r in rows)
        metrics[arm]=dict(n=len(rows),correct=sum(r['arms'][arm]['choice']==r['label'] for r in rows),
            actual_model_calls=sum(r['arms'][arm]['actual_model_calls'] for r in rows),
            actual_scored_questions=sum(r['arms'][arm]['actual_scored_questions'] for r in rows),
            unused_prefetched_questions=sum(len(r['arms'][arm]['unused_prefetched_questions']) for r in rows),
            mean_wall_ms=sum(tt)/len(tt),median_wall_ms=(tt[15]+tt[16])/2,p95_wall_ms=tt[30],
            mean_http_ms=sum(r['arms'][arm]['model_http_sum_ms'] for r in rows)/len(rows),
            peak_allocated_mib=max(r['arms'][arm]['peak_allocated_mib'] for r in rows))
    report=dict(metrics=metrics,actual_model_calls=status['actual_model_calls'],
        parity={k:sum(not r[k] for r in parity) for k in ('full_choice_equal','adaptive_choice_equal','adaptive_queries_equal')},
        repeated_answer_mismatches=sum(not r['answer_equal'] for r in pairs),
        maximum_probability_difference=max(r['maximum_probability_difference'] for r in pairs),
        mean_ratios={a+'_over_'+b:metrics[a]['mean_wall_ms']/metrics[b]['mean_wall_ms'] for a,b in (
            ('adaptive_single','full_single'),('adaptive_single','full_paired'),('adaptive_paired','full_paired'))},
        warmup_excluded=1,heldout_allowed=False,purpose=f['purpose'])
    write_jsonl(output/'scored.jsonl',rows);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','cpu-audit','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    elif a.phase=='cpu-audit':cpu_audit(a.root,a.output)
    else:score(a.root,a.output)
