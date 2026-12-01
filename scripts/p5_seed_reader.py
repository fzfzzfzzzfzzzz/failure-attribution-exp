"""Same-input cross-seed local-reader diagnosis, without retraining or seed selection."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, OUT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.eval.score import score_pair
from p2_common import body_hash, public_actor
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_goal_events import select
from p5_task_fidelity import CRITERIA


DIRECTORY = ROOT/'results/p5_seed_reader_v1'
TAGS = ('lr2e-5_s42', 'lr2e-5_s43', 'lr2e-5_s44')


def parent_cases(kind):
    roots = ['p5_task_fidelity_v1'] if kind == 'fixture' else ['p5_local_goal_v1', 'p5_request_coverage_v1']
    plans = [read_json(ROOT/'results'/r/'inputs/plan.json') for r in roots]
    for plan in plans: validate(plan)
    cases = [c for p in plans for c in p['cases']]
    if len({c['trace_id'] for c in cases}) != len(cases): raise ValueError('duplicate case')
    return roots, plans, cases


def prepare(kind, output):
    roots, parents, cases = parent_cases(kind)
    if kind == 'development':
        for tag in TAGS[1:]:
            report = read_json(DIRECTORY/f'fixture_{tag}_comparison/metrics.json')
            if not report['development_extension_allowed']: raise ValueError('synthetic reader gate failed')
    selection = read_json(OUT/'selection.json')
    output.mkdir(parents=True, exist_ok=False)
    metadata = {}
    for tag in TAGS[1:]:
        plan = dict(split='dev', tag=tag, checkpoint=selection['checkpoints'][tag],
            p3_protocol_hash=digest(frozen()), budget=4096, cases=cases,
            source={n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name, 'p5_fixed_requests.py')},
            parent_plans={r:sha256_file(ROOT/'results'/r/'inputs/plan.json') for r in roots},
            scope='Exact same public requests, existing trained seed only. No new fitting or seed selection.')
        for c in cases:
            if body_hash(c['request']) != c['request_sha256'] or c['input_tokens'] > 4096: raise ValueError('request changed')
        path = output/f'{tag}_plan.json'; write_json(path, plan)
        metadata[tag] = dict(calls=len(cases), sha256=sha256_file(path))
    print(json.dumps(metadata))


def mean_answer(answers):
    probabilities = {k:sum(a['probabilities'][k] for a in answers)/len(answers) for k in CRITERIA}
    return dict(choice=max(probabilities, key=probabilities.get), probabilities=probabilities)


def score_development(output):
    roots, parents, cases = parent_cases('development')
    raw = {}; seals = {}
    first = {}
    for root in roots:
        status, records = sealed_run(ROOT/'results'/root/'run')
        if status['plan_sha256'] != sha256_file(ROOT/'results'/root/'inputs/plan.json'): raise ValueError('cached seed42 mismatch')
        first.update(records); seals[root] = status['prediction_sha256']
    raw[TAGS[0]] = first
    for tag in TAGS[1:]:
        path = DIRECTORY/f'development_inputs/{tag}_plan.json'; plan = read_json(path); validate(plan)
        status, records = sealed_run(DIRECTORY/f'development_{tag}_run')
        if status['plan_sha256'] != sha256_file(path) or list(records) != [c['trace_id'] for c in cases]: raise ValueError('new seed run mismatch')
        raw[tag] = records; seals[tag] = status['prediction_sha256']
    old = {r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_observation_position_v1/development/decisions.jsonl')}
    parent = parents[-1]; pending = []
    for r in parent['records']:
        key=r['trace_id']; base=r['base_answer']['choice']; info=r['eligibility']; symbolic=r['symbolic_choice']
        by_seed={tag:{c['step_id']:raw[tag][c['trace_id']]['response']['answers']['fidelity'] for c in cases if c['parent_id']==key} for tag in TAGS}
        mean={node:mean_answer([by_seed[tag][node] for tag in TAGS]) for node in by_seed[TAGS[0]]}
        proposals={}; events={}
        for tag, answers in {**by_seed,'mean':mean}.items(): proposals[tag],events[tag]=select(info,answers,r['pool'])
        unanimous=proposals['mean']
        if any(proposals[tag] != unanimous for tag in TAGS): unanimous=None
        proposals['unanimous']=unanimous
        selected={m:old[key]['selected'][m] for m in ('p3_kev','excerpt_review','expanded_combined','observation_combined')}
        for name,proposed in proposals.items():
            combined=symbolic if symbolic!=base else (proposed or base)
            if symbolic!=base and proposed and proposed!=symbolic: combined=base
            selected[name+'_combined']=combined
        pending.append(dict(trace_id=key,selected=selected,proposals=proposals,event_answers=events,
            reader_disagreement=any(proposals[tag]!=proposals[TAGS[0]] for tag in TAGS[1:]),
            total_reader_ms=sum(raw[tag][c['trace_id']]['latency_ms'] for tag in TAGS for c in cases if c['parent_id']==key)))
    output.mkdir(parents=True,exist_ok=False); write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seals.json',dict(raw_prediction_sha256=seals,decisions_sha256=sha256_file(output/'decisions.jsonl'),source_sha256=sha256_file(__file__)))
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation/lr2e-5_s42/dev/scored_predictions.jsonl')}
    scored=[]
    for r,row in zip(parent['records'],pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in pending[0]['selected']}
    primary=metrics['unanimous_combined']
    report=dict(metrics=metrics,heldout_allowed=primary['harmed']==0 and all(primary['step']>metrics[m]['step'] and primary['joint']>=metrics[m]['joint'] for m in ('p3_kev','excerpt_review','expanded_combined','observation_combined')),
        traces_with_reader_disagreement=sum(r['reader_disagreement'] for r in pending),new_calls=2*len(cases),total_reader_calls=3*len(cases),
        mean_total_reader_ms=sum(r['total_reader_ms'] for r in pending)/len(pending),peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for rr in raw.values() for r in rr.values()),
        scope='Three existing checkpoints; three times reader compute, unchanged seed42 base prediction. Synthetic diagnostics and load time excluded.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare-fixture','prepare-development','score-development'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase.startswith('prepare'):prepare(a.phase.split('-')[1],a.output)
    else:score_development(a.output)
