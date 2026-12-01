"""Ambiguity-aware minimal source explanations for sealed verifiable witness graphs."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import time
from p3f_common import ROOT,OUT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_pair_consistency import development_records


def diagnoses(conflicts):
    """All inclusion-minimal hitting sets; empty conflict means inconsistency."""
    unique=set(map(frozenset,conflicts))
    if frozenset() in unique:return []
    # Superset conflicts add no constraints; do not count duplicate probes as votes.
    minimal=sorted([c for c in unique if not any(d<c for d in unique)],key=lambda c:(len(c),sorted(c)))
    current={frozenset()}
    for conflict in minimal:
        candidates={d for d in current if d&conflict}
        candidates.update(d|{v} for d in current if not d&conflict for v in conflict)
        current={d for d in candidates if not any(e<d for e in candidates)}
    return sorted([sorted(s) for s in current],key=lambda s:(len(s),s))


def choose(conflicts,candidates):
    explanations=diagnoses(conflicts)
    union=set().union(*map(set,explanations)) if explanations else set()
    selected=next(iter(union)) if len(union)==1 and union<=set(candidates) else None
    return dict(minimal_explanations=explanations,possible_sources=sorted(union),unique_candidate=selected)


def run(output):
    original=ROOT/'results/p5_witness_flow_v2/development'
    gate=read_json(original/'metrics.json')
    for name,h in gate['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:raise ValueError('original evidence generator changed')
    graphs={r['trace_id']:r for r in read_json(original/'graph_audit.json')}
    old={r['trace_id']:r for r in read_jsonl(original/'decisions.jsonl')}
    parent,records=development_records();pending=[];audits=[]
    for r in records:
        begin=time.perf_counter_ns();key=r['trace_id'];base=r['base_answer']['choice'];selected=base
        if key in graphs:
            graph=graphs[key];conflicts=list(graph['result']['active_witnesses'].values())
            result=choose(conflicts,r['pool'])
            selected=result['unique_candidate'] or base
            audits.append(dict(trace_id=key,conflicts=conflicts,candidates=r['pool'],result=result))
        pending.append(dict(trace_id=key,selected=dict(p3_kev=base,witness_flow=old[key]['selected']['witness_flow'],minimal_diagnosis=selected),
                            added_cpu_ms=(time.perf_counter_ns()-begin)/1e6))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending);write_json(output/'diagnosis_audit.json',audits)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/parent['tag']/'dev/scored_predictions.jsonl')}
    scored=[]
    for r,row in zip(records,pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        methods={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}
        scored.append({**row,'methods':methods})
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in ('p3_kev','witness_flow','minimal_diagnosis')}
    report=dict(metrics=metrics,new_model_calls=0,new_program_runs=0,
        changed_from_witness_flow=sum(r['selected']['minimal_diagnosis']!=r['selected']['witness_flow'] for r in pending),
        mean_added_cpu_ms=sum(r['added_cpu_ms'] for r in pending)/len(pending),source_sha256=sha256_file(__file__),
        graph_audit_sha256=sha256_file(original/'graph_audit.json'),
        scope='Reused sealed observations; minimal fault explanation under a limited witness model, not an executed repair or unconditional causal proof.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
