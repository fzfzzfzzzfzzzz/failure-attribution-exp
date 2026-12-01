"""Rank all frozen candidates by own-body evidence lift, accounting for quantization."""
import argparse
import json
import math
from pathlib import Path
from p3f_common import ROOT,OUT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_union_pilot import MARGIN


DELTA=0.00005


def interval(p):
    if not 0<=p<=1:raise ValueError('invalid probability')
    return max(0,p-DELTA),min(1,p+DELTA)


def lift_choice(base,full,denominators,prior=None):
    if set(full)!=set(denominators) or (prior is not None and not set(full)<=set(prior)):raise ValueError('candidate mismatch')
    scores={};bounds={}
    for s,p in full.items():
        numerator=interval(p);denominator=interval(denominators[s]);factor=interval(prior[s]) if prior is not None else (1,1)
        lo=factor[0]*numerator[0]/denominator[1] if denominator[1] else 0
        hi=factor[1]*numerator[1]/denominator[0] if denominator[0] else math.inf
        scores[s]=(prior[s] if prior is not None else 1)*p/max(denominators[s],DELTA)
        bounds[s]=(lo,hi)
    total=sum(scores.values())
    central={s:v/total if total else 1/len(scores) for s,v in scores.items()}
    normalized={}
    for s,(lo,hi) in bounds.items():
        other_hi=sum(v[1] for k,v in bounds.items() if k!=s);other_lo=sum(v[0] for k,v in bounds.items() if k!=s)
        lower=0 if math.isinf(other_hi) or lo+other_hi==0 else lo/(lo+other_hi)
        upper=1 if math.isinf(hi) or hi+other_lo==0 else hi/(hi+other_lo)
        normalized[s]=dict(lower=lower,upper=upper)
    winner=max(central,key=central.get);margin=normalized[winner]['lower']-max(v['upper'] for s,v in normalized.items() if s!=winner)
    positive=interval(full[winner])[0]>interval(denominators[winner])[1]
    selected=winner if winner!=base and positive and margin>=MARGIN else base
    return dict(selected=selected,winner=winner,central_scores=central,normalized_intervals=normalized,
        conservative_margin=margin,own_evidence_positive=positive,
        unbounded_denominator_candidates=[s for s,v in bounds.items() if math.isinf(v[1])])


def run(output):
    root=ROOT/'results/p5_evidence_sensitivity_v1';path=root/'inputs/plan.json';plan=read_json(path);validate(plan);status,raw=sealed_run(root/'run')
    if status['plan_sha256']!=sha256_file(path):raise ValueError('sensitivity plan changed')
    previous_path=ROOT/'results/p5_request_coverage_v1/comparison/decisions.jsonl';previous={r['trace_id']:r for r in read_jsonl(previous_path)}
    pending=[]
    for r in plan['records']:
        key=r['trace_id'];base=r['base_answer']['choice'];old=previous[key];outcomes={};selected={**old['selected']}
        if r['route']=='review' and set(r['pool'])==set(r['evaluable']):
            full=raw[key+'__full']['response']['answers']['decisive_step']['probabilities']
            own={s:raw[key+'__'+s]['response']['answers']['decisive_step']['probabilities'][s] for s in r['pool']}
            background=raw[key+'__background']['response']['answers']['decisive_step']['probabilities']
            outcomes['own_lift']=lift_choice(base,full,own)
            outcomes['prior_own_lift']=lift_choice(base,full,own,r['base_answer']['probabilities'])
            outcomes['background_lift']=lift_choice(base,full,background)
        for method in ('own_lift','prior_own_lift','background_lift'):selected[method]=outcomes[method]['selected'] if outcomes else base
        semantic=selected['expanded_combined'];proposal=selected['prior_own_lift']
        combined=semantic if semantic!=base else proposal
        if semantic!=base and proposal!=base and proposal!=semantic:combined=base
        selected['lift_combined']=combined
        pending.append(dict(trace_id=key,selected=selected,diagnostics=outcomes))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev/scored_predictions.jsonl')};scored=[]
    for r,row in zip(plan['records'],pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
    methods=('p3_kev','excerpt_review','expanded_combined','expanded_first_combined','own_lift','prior_own_lift','background_lift','lift_combined')
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in methods}
    report=dict(metrics=metrics,heldout_allowed=all(metrics['lift_combined']['step']>metrics[m]['step'] and metrics['lift_combined']['joint']>=metrics[m]['joint'] for m in methods[:4]),
        new_model_calls=0,reused_sensitivity_calls=len(raw),sensitivity_mean_ms=sum(r['latency_ms'] for r in raw.values())/140,
        source_sha256=sha256_file(__file__),plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'],previous_decisions_sha256=sha256_file(previous_path),
        scope='Offline score computation on actual previous calls. Derived normalized scores are not calibrated posteriors; no true execution intervention.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
