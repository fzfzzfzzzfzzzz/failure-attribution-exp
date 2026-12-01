"""Offline verified switch filtering with a mandatory matched-domain control."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, OUT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_pair_consistency import development_records
from p5_replacement_rules import replacements
from p5_origin_validation import veto
from p5_context_pilot import sealed_run
from p5_joint_evidence import certificates, EXEC


METHODS=('p3_kev','origin_veto','supported_domain','verified_violation','first_observed_violation')


def origin_outputs():
    paths=[ROOT/'results/p5_origin_v1/dev_run', ROOT/'results/p5_origin_validation_v1/remaining_dev_origins']
    results={}
    for path in paths:
        status,rows=sealed_run(path)
        for key,row in rows.items():
            if row['response']:results[key]=row['response']['answers']['error_origin']
    return results


def signatures():
    certificates()  # Validate the original code/input/output seals first.
    plan=read_json(EXEC/'inputs/plan.json')
    observations={r['id']:r for r in read_jsonl(EXEC/'run/observations.jsonl')}
    by_trace={}
    for job in plan['jobs']:
        values=list(map(int,observations[job['id']]['runs'][0]['stdout'].split()))
        found=set()
        for probe in plan['probes']:
            i=probe['probe_id'];b,s,e,f=values[4*i:4*i+4]
            checks={'lower_bound':b>=2*min(probe['base']['a']),'scale':s==2*b,
                    'resource':e<=b,'target':f>=b}
            found.update((i,k) for k,valid in checks.items() if not valid)
        by_trace.setdefault(job['trace_id'],{})[job['step_id']]=found
    return by_trace


def run(output):
    parent,records=development_records();available=signatures();origins=origin_outputs()
    _,initial=sealed_run(ROOT/'results/p5_path_evidence_v1/dev_run')
    _,remaining=sealed_run(ROOT/'results/p5_origin_validation_v1/remaining_dev_review')
    pending=[]
    for record in records:
        key=record['trace_id'];base=record['base_answer']['choice'];proposal=base
        if record['route']=='review':
            if key in initial:
                row=initial[key];answer=row['review_calls'][row['review_call_source']['path_review']]['response']['answers']['decisive_step']
            else:answer=remaining[key+'__path_review']['response']['answers']['decisive_step']
            proposal=replacements(record['base_answer'],answer)[0]['margin_only']
            if proposal!=base:
                if key not in origins:raise ValueError('origin cache missing')
                if veto(origins[key]):proposal=base
        tested=available.get(key,{})
        domain=proposal in tested
        verified=domain and bool(tested[proposal])
        earlier={s:found for s,found in tested.items() if s<proposal}
        retained=verified and any(tested[proposal]&found for found in earlier.values())
        selected={'p3_kev':base,'origin_veto':proposal,
                  'supported_domain':proposal if domain else base,
                  'verified_violation':proposal if verified else base,
                  'first_observed_violation':proposal if verified and not retained else base}
        pending.append(dict(trace_id=key,selected=selected,route=record['route'],
                            supported=domain,verified=verified,earlier_tested=list(earlier),
                            shared_with_earlier=bool(retained),
                            scope='Untested upstream nodes are not proven correct.'))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/parent['tag']/'dev/scored_predictions.jsonl')}
    scored=[]
    for record,row in zip(records,pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in record['headers']}
        scores={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[row['trace_id']]) for m,s in row['selected'].items()}
        scored.append({**row,'methods':scores})
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),
        joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),
        wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),
        rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in METHODS}
    distinguish=sum(r['selected']['first_observed_violation']!=r['selected']['supported_domain'] for r in scored)
    result=dict(metrics=metrics,different_from_domain_control=distinguish,
                heldout_allowed=metrics['first_observed_violation']['step']>metrics['supported_domain']['step']
                    and metrics['first_observed_violation']['step']>metrics['p3_kev']['step']
                    and metrics['first_observed_violation']['joint']>=metrics['p3_kev']['joint'],
                new_model_calls=0,scope='Exploratory offline filter using previously executed and sealed model/program observations.',
                source_sha256=sha256_file(__file__),execution_prediction_sha256=sha256_file(EXEC/'run/observations.jsonl'))
    write_jsonl(output/'scored_predictions.jsonl',scored);write_json(output/'metrics.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
