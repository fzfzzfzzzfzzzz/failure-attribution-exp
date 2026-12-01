"""Frozen-evidence all-pairs comparison with order-robust replacement."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from p3f_common import ROOT, OUT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from p2_common import body_hash, public_actor
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate


DEST = ROOT/'results/p5_pair_consistency_v1'
THRESHOLD = .575
BASELINES = ('p3_kev', 'excerpt_review', 'path_margin')
METHODS = (*BASELINES, 'mean_condorcet', 'robust_condorcet')


def winners(pool, observations):
    """All edges must be observed in both option orders; incomplete runs cannot win."""
    expected = {(a,b) for a,b in combinations(pool, 2)}
    if set(observations) != expected:
        raise ValueError('missing or extra comparison')
    lower, means = {}, {}
    order_flips = 0
    for (a,b), probabilities in observations.items():
        if len(probabilities) != 2:
            raise ValueError('missing option-order replication')
        for p in probabilities:
            if set(p) != {a,b} or not all(0<=v<=1 for v in p.values()) or abs(sum(p.values())-1)>.0002:
                raise ValueError('invalid pair distribution')
        order_flips += (probabilities[0][a]>.5) != (probabilities[1][a]>.5)
        for x,y in ((a,b),(b,a)):
            lower[x,y] = min(p[x] for p in probabilities)
            means[x,y] = sum(p[x] for p in probabilities)/2
    robust = [a for a in pool if all(lower[a,b]>=THRESHOLD for b in pool if b!=a)]
    mean = [a for a in pool if all(means[a,b]>=THRESHOLD for b in pool if b!=a)]
    if len(robust)>1 or len(mean)>1:
        raise ValueError('inconsistent unique-winner property')
    cycles = []
    for a,b,c in combinations(pool,3):
        if all(means[x,y]>.5 for x,y in ((a,b),(b,c),(c,a))) or all(means[x,y]>.5 for x,y in ((b,a),(c,b),(a,c))):
            cycles.append([a,b,c])
    return dict(robust_condorcet=robust[0] if robust else None,
                mean_condorcet=mean[0] if mean else None,
                order_flips=order_flips, cycles=cycles,
                mean_win_probability={a:sum(means[a,b] for b in pool if b!=a)/(len(pool)-1) for a in pool})


def development_records():
    parent=ROOT/'results/p5_path_evidence_v1'
    old=read_json(parent/'dev_inputs/plan.json')
    status, rows=sealed_run(parent/'dev_run')
    if status['plan_sha256']!=sha256_file(parent/'dev_inputs/plan.json'):
        raise ValueError('prior sealed input differs')
    records=[]
    for c in old['cases']:
        row=rows[c['trace_id']]
        request=row['review_calls'][row['review_call_source']['path_review']]['request'] if row['route']=='review' else None
        records.append(dict(trace_id=c['trace_id'],route=row['route'],pool=c['fixed_pools']['union'],
                            headers=c['headers'],base_answer=row['response']['answers']['decisive_step'],
                            path_request=request,cohort='original24'))
    more=ROOT/'results/p5_origin_validation_v1/remaining_dev_inputs/plan.json'
    p=read_json(more); reqs={c['trace_id']:c['request'] for c in p['cases']}
    records += [dict(trace_id=c['trace_id'],route=c['route'],pool=c['candidate_pool'],headers=c['headers'],
                     base_answer=c['base_answer'],path_request=reqs[c['trace_id']+'__path_review'],cohort='remaining116')
                for c in p['records']]
    if len(records)!=140 or set(r['trace_id'] for r in records)!=set(frozen()['splits']['dev']):
        raise ValueError('development membership differs')
    return old, records


def prepare(split, output, gate):
    if split=='dev':
        parent, records=development_records()
    else:
        check=read_json(gate)
        if check['split']!='dev' or not check['heldout_allowed'] or check['source']!=sources():
            raise ValueError('full development gate failed')
        name='holdout' if split=='framework_holdout' else 'ww'
        parent=read_json(ROOT/f'results/p5_origin_validation_v1/{name}_inputs/plan.json')
        requests={c['trace_id']:c['request'] for c in parent['cases']}
        records=[dict(trace_id=c['trace_id'],route=c['route'],pool=c['candidate_pool'],headers=c['headers'],
                      base_answer=c['base_answer'],path_request=requests[c['trace_id']+'__path_review'],cohort=split)
                 for c in parent['records']]
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases=[]
    for record in records:
        request=record.pop('path_request')
        record['state_sha256']=digest(request['state']) if request else None
        if record['route']!='review': continue
        question=request['questions']['decisive_step']
        if set(question['criteria'])!=set(record['pool']): raise ValueError('pool mismatch')
        for a,b in combinations(record['pool'],2):
            for orientation,order in enumerate(((a,b),(b,a))):
                req=dict(model='kev-4b',state=request['state'],questions={'decisive_step':{
                    **question,'criteria':{s:question['criteria'][s] for s in order}}})
                tokens=encoder.count_request(req)
                if tokens>4096: raise ValueError('budget exceeded')
                cases.append(dict(trace_id=f'{record["trace_id"]}__{a}_{b}__{orientation}',
                                  parent_id=record['trace_id'],pair=[a,b],orientation=orientation,
                                  request=req,request_sha256=body_hash(req),input_tokens=tokens))
    plan=dict(split=split,tag=parent['tag'],checkpoint=parent['checkpoint'],p3_protocol_hash=digest(frozen()),
              source=sources(),budget=4096,cases=cases,records=records,threshold=THRESHOLD,
              gate_sha256=sha256_file(gate) if gate else None,
              rule='A unique candidate must beat every opponent with p>=0.575 in both option orders; else keep base.')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'plan.json',plan)
    print(json.dumps(dict(n=len(records),routed=sum(r['route']=='review' for r in records),calls=len(cases),
                          input_tokens_total=sum(c['input_tokens'] for c in cases),
                          max_tokens=max(c['input_tokens'] for c in cases),sha256=sha256_file(output/'plan.json'))))


def sources():
    return {n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_fixed_requests.py')}


def score(plan_path,run):
    plan=read_json(plan_path);validate(plan)
    status,rows=sealed_run(run)
    if status['plan_sha256']!=sha256_file(plan_path) or list(rows)!=[c['trace_id'] for c in plan['cases']]:
        raise ValueError('sealed outputs differ')
    records={r['trace_id']:r for r in plan['records']}
    observations={key:{} for key in records}
    latency=dict.fromkeys(records,0.0)
    for c in plan['cases']:
        record=records[c['parent_id']]
        if digest(c['request']['state'])!=record['state_sha256']: raise ValueError('evidence changed')
        pair=tuple(c['pair'])
        group=observations[c['parent_id']].setdefault(pair,[None,None])
        if group[c['orientation']] is not None: raise ValueError('duplicate orientation')
        group[c['orientation']]=rows[c['trace_id']]['response']['answers']['decisive_step']['probabilities']
        latency[c['parent_id']]+=rows[c['trace_id']]['latency_ms']
    pending=[]
    for key,record in records.items():
        base=record['base_answer']['choice']
        outcome=winners(record['pool'],observations[key]) if record['route']=='review' else None
        selected={m:(outcome[m] or base) if outcome else base for m in ('mean_condorcet','robust_condorcet')}
        pending.append(dict(trace_id=key,cohort=record['cohort'],route=record['route'],selected=selected,
                            tournament=outcome,pairs=[dict(pair=list(pair),orientations=p) for pair,p in observations[key].items()],
                            added_latency_ms=latency[key]))
    # Selection is sealed independently of labels and comparison baseline correctness.
    write_jsonl(run/'decisions.jsonl',pending)
    if plan['split']=='dev':
        previous=ROOT/'results/p5_origin_validation_v1/full_dev_audit/scored_predictions.jsonl'
    else:
        name='holdout' if plan['split']=='framework_holdout' else 'ww'
        previous=ROOT/f'results/p5_origin_validation_v1/{name}_origins/scored_predictions.jsonl'
    baselines={r['trace_id']:r for r in read_jsonl(previous)}
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/plan['split']/'scored_predictions.jsonl')}
    scored=[]
    for row in pending:
        key=row['trace_id'];actors={h['step_id']:public_actor(h['agent_id']) for h in records[key]['headers']}
        selected={**{m:baselines[key]['selected'][m] for m in BASELINES},**row['selected']}
        methods={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[key]) for m,s in selected.items()}
        scored.append({**row,'selected':selected,'methods':methods})
    def aggregate(subset):
        return {m:dict(n=len(subset),step=sum(r['methods'][m]['step_correct'] for r in subset),
                 joint=sum(r['methods'][m]['joint_correct'] for r in subset),
                 replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in subset),
                 wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in subset),
                 harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in subset),
                 rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in subset)) for m in METHODS}
    metrics=aggregate(scored)
    passed=all(metrics['robust_condorcet']['step']>metrics[m]['step'] and metrics['robust_condorcet']['joint']>=metrics[m]['joint'] for m in BASELINES)
    report=dict(split=plan['split'],metrics=metrics,source=sources(),heldout_allowed=passed,
                cohorts={k:aggregate([r for r in scored if r['cohort']==k]) for k in sorted({r['cohort'] for r in scored})},
                runtime=dict(actual_calls=len(rows),mean_added_ms_per_trace=sum(latency.values())/len(scored),
                             mean_added_ms_per_review=sum(latency.values())/sum(r['route']=='review' for r in scored),
                             total_input_tokens=sum(c['input_tokens'] for c in plan['cases']),
                             peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in rows.values())),
                cycles=sum(bool(r['tournament'] and r['tournament']['cycles']) for r in scored),
                order_flips=sum(r['tournament']['order_flips'] for r in scored if r['tournament']))
    write_jsonl(run/'scored_predictions.jsonl',scored);write_json(run/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','score'));p.add_argument('--split',default='dev',choices=('dev','framework_holdout','ww_locked'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--gate',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.split,a.output,a.gate)
    else:score(a.plan,a.output)
