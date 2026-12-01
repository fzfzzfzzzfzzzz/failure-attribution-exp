"""Separate native questions without changing their text or public state."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate
from p5_factored_origin import classify


PARENT = ROOT/'results/p5_factored_origin_v1/inputs/plan.json'


def prepare(output):
    old = read_json(PARENT)
    validate(old)
    encoder = Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases = []
    for c in old['cases']:
        if not c['diagnostic']: continue
        for qid, q in c['request']['questions'].items():
            request = dict(model='kev-4b', state=c['request']['state'], questions={qid:q})
            cases.append(dict(trace_id=c['trace_id']+'__'+qid, parent_id=c['trace_id'], qid=qid,
                              request=request, request_sha256=body_hash(request), input_tokens=encoder.count_request(request)))
    plan = dict(split='dev', tag=old['tag'], checkpoint=old['checkpoint'],
                p3_protocol_hash=digest(frozen()), budget=4096, cases=cases,
                parent_sha256=sha256_file(PARENT),
                source={**old['source'], Path(__file__).name:sha256_file(__file__)})
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'plan.json', plan)
    print(json.dumps(dict(calls=len(cases), sha256=sha256_file(output/'plan.json'))))


def score(plan_path, run):
    plan = read_json(plan_path); validate(plan)
    status, rows = sealed_run(run)
    _, parent = sealed_run(ROOT/'results/p5_factored_origin_v1/run')
    if sha256_file(PARENT) != plan['parent_sha256'] or status['plan_sha256'] != sha256_file(plan_path):
        raise ValueError('plan mismatch')
    if list(rows) != [r['trace_id'] for r in plan['cases']]: raise ValueError('membership mismatch')
    comparisons, grouped = [], {}
    for c in plan['cases']:
        answer = rows[c['trace_id']]['response']['answers'][c['qid']]
        old = parent[c['parent_id']]['response']['answers'][c['qid']]
        if set(answer['probabilities']) != set(old['probabilities']): raise ValueError('keys differ')
        comparisons.append(dict(trace_id=c['trace_id'], single=answer, packed=old,
                                max_abs_dp=max(abs(p-old['probabilities'][k]) for k,p in answer['probabilities'].items()),
                                flipped=answer['choice']!=old['choice']))
        grouped.setdefault(c['parent_id'], {})[c['qid']] = answer
    labels = read_json(ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json')
    metric = dict(n_attributes=len(comparisons), flipped=sum(r['flipped'] for r in comparisons),
                  max_abs_dp=max(r['max_abs_dp'] for r in comparisons),
                  single_correct=sum(classify(ans)==labels[key] for key,ans in grouped.items()),
                  synthetic_n=len(grouped))
    write_jsonl(run/'comparisons.jsonl', comparisons)
    write_json(run/'metrics.json', metric)
    print(json.dumps(metric))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare','score'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:score(a.plan,a.output)
