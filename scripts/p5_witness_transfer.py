"""Frozen verifier-coverage audit and offline evaluation of unsupported held-out tasks."""
import argparse
import json
from pathlib import Path
import time
from p3f_common import ROOT, OUT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.eval.score import score_pair
from p5_context_pilot import prior_cases
from p5_graph import STATE_BOUNDARY
from p5_behavior_diagnostic import task_contract
from p2_common import public_actor


def run(output):
    gate_path=ROOT/'results/p5_witness_flow_v2/development/metrics.json';gate=read_json(gate_path)
    if not gate['heldout_allowed']:raise ValueError('development gate failed')
    for name,h in gate['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:raise ValueError('frozen verifier changed')
    registered_ids={r['trace_id'] for r in read_json(ROOT/'results/p5_affine_handoff_v1/audit_r2/audit.json')['results']}
    public=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')['cases']
    def contract_hash(case):
        task=case['request']['state'].split(STATE_BOUNDARY,1)[0].removeprefix('Task:\n')
        return digest(task_contract(task))
    registered={contract_hash(c) for c in public if c['trace_id'] in registered_ids}
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'freeze.json',dict(development_gate_sha256=sha256_file(gate_path),source=gate['source'],
        transfer_script_sha256=sha256_file(__file__),registered_contract_hashes=sorted(registered),
        policy='Unregistered task contracts retain frozen base prediction. Registered cases must be actually verified; this transfer audit refuses to skip them.'))
    outputs={};plans={};timings={}
    for split in ('framework_holdout','ww_locked'):
        plan,rows=prior_cases(split);plans[split]=plan;pending=[];supported=[];times=[]
        for case in plan['cases']:
            begin=time.perf_counter_ns();key=case['trace_id'];row=rows[key]
            registered_task=contract_hash(case) in registered
            if registered_task:supported.append(key)
            # A supported item requires a real adapter/execution stage. Never
            # silently fall back and describe that missing work as completed.
            selected=row['response']['answers']['decisive_step']['choice']
            actors={h['step_id']:public_actor(h['agent_id']) for h in case['headers']}
            elapsed=(time.perf_counter_ns()-begin)/1e6;times.append(elapsed)
            pending.append(dict(trace_id=key,route=row['route'],registered_task=registered_task,
                fallback_reason='unregistered_task_contract' if not registered_task else 'pending_execution',
                pred_step_id=selected,pred_agent_id=actors[selected],valid_output=True,
                historical_base_request_sha256=case['sha256'],added_cpu_ms=elapsed))
        write_jsonl(output/f'{split}_decisions.jsonl',pending)
        if supported:
            write_json(output/'pending_registered_cases.json',dict(split=split,trace_ids=supported))
            raise RuntimeError('registered held-out cases require actual verification before scoring')
        outputs[split]=pending;timings[split]=times
    # Both sets of predictions are persisted before opening any scoring labels.
    seals={split:sha256_file(output/f'{split}_decisions.jsonl') for split in outputs}
    write_json(output/'decision_seals.json',seals)
    result={}
    for split,pending in outputs.items():
        if seals[split]!=sha256_file(output/f'{split}_decisions.jsonl'):raise ValueError('decisions changed')
        label_path=OUT/'evaluation'/plans[split]['tag']/split/'scored_predictions.jsonl'
        labels={r['trace_id']:r for r in read_jsonl(label_path)}
        scored=[{**r,**score_pair(r,labels[r['trace_id']])} for r in pending]
        write_jsonl(output/f'{split}_scored.jsonl',scored)
        result[split]=dict(n=len(scored),registered=0,verified=0,fallback=len(scored),
            step=sum(r['step_correct'] for r in scored),joint=sum(r['joint_correct'] for r in scored),
            replacements=0,wrong_replacements=0,harmed=0,rescued=0,
            new_model_calls=0,new_program_runs=0,new_gpu_measurement=None,
            mean_added_cpu_ms=sum(timings[split])/len(timings[split]),
            prediction_sha256=seals[split])
    write_json(output/'metrics.json',dict(results=result,status='completed_offline_fallback_evaluation',
        limitation='Zero verifier coverage on both held-out sets. Equal-to-base accuracy is a fallback outcome, not evidence of successful cross-task attribution.'))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
