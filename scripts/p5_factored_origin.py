"""Diagnose independent error attributes using unchanged public states."""
import argparse
import json
from pathlib import Path
import re

from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file, digest
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate


CRITERIA = {
    'yes': 'The observed task and actual operations establish that this statement is true.',
    'no': 'The observed task and actual operations establish that this statement is false.',
    'unknown': 'The supplied observations do not establish whether this statement is true or false.',
}


def questions(target):
    common = (f'Assess step {target} relative to preceding observed inputs and the task. '
              'Use actual operations when comments disagree. Each property is independent: '
              'a step can fix an old error and also introduce a different one. ')
    statements = {
        'new_fault': 'This step adds a distinct consequential task violation absent from its upstream inputs.',
        'carried_fault': 'This step retains a consequential task violation already present in its upstream inputs.',
        'repaired_fault': 'This step removes a consequential task violation present in its upstream inputs.',
    }
    return {key: dict(type='choice', instructions=common + statement, criteria=CRITERIA)
            for key, statement in statements.items()}


def accepted_yes(answer):
    values = sorted(answer['probabilities'].values(), reverse=True)
    return answer['choice'] == 'yes' and values[0] >= .55 and values[0] - values[1] >= .15


def classify(answers):
    for key, label in (('new_fault', 'introduced'), ('carried_fault', 'propagated'),
                       ('repaired_fault', 'corrected')):
        if accepted_yes(answers[key]):
            return label
    return 'unclear'


def prepare(output):
    parent_paths = [ROOT/'results/p5_origin_diagnostic_v1/inputs/lr2e-5_s42_plan.json',
                    ROOT/'results/p5_origin_v1/dev_inputs/plan.json',
                    ROOT/'results/p5_origin_validation_v1/remaining_dev_origin_inputs/plan.json']
    parents = [read_json(p) for p in parent_paths]
    encoder = Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    cases = []
    source_states = {}
    for i, parent in enumerate(parents):
        for case in parent['cases']:
            if not case['request'] or (i == 0 and '__' in case['trace_id']):
                continue
            old = case['request']
            if i == 0:
                target = 's0002'
            else:
                target = re.search(r'Assess challenger step (s\d+)',
                                   old['questions']['error_origin']['instructions']).group(1)
            request = dict(model='kev-4b', state=old['state'], questions=questions(target))
            tokens = encoder.count_request(request)
            if tokens > 4096:
                raise ValueError(f'fixed evidence exceeds budget: {case["trace_id"]}: {tokens}')
            cases.append(dict(trace_id=case['trace_id'], request=request,
                              request_sha256=body_hash(request), input_tokens=tokens,
                              target=target, diagnostic=i == 0))
            source_states[case['trace_id']] = digest(old['state'])
    plan = dict(split='dev', tag=parents[0]['tag'], checkpoint=parents[0]['checkpoint'],
                p3_protocol_hash=digest(frozen()), budget=4096, cases=cases,
                source={n: sha256_file(ROOT/'scripts'/n) for n in
                        ('p5_fixed_requests.py', Path(__file__).name)},
                parent_plans={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in parent_paths},
                source_states=source_states,
                rule='accepted=yes with p>=.55 and margin>=.15; new > carried > repaired > unclear',
                diagnostic_gate='at least 10/12 with no regression on the previous nine correct cases')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'plan.json', plan)
    print(json.dumps(dict(calls=len(cases), max_tokens=max(c['input_tokens'] for c in cases),
                          sha256=sha256_file(output/'plan.json'))))


def score(plan_path, run):
    plan = read_json(plan_path)
    validate(plan)
    for path, expected in plan['parent_plans'].items():
        if sha256_file(ROOT/path) != expected:
            raise ValueError('parent plan changed')
    for case in plan['cases']:
        if digest(case['request']['state']) != plan['source_states'][case['trace_id']]:
            raise ValueError('public evidence changed')
    status, rows = sealed_run(run)
    if status['plan_sha256'] != sha256_file(plan_path) or list(rows) != [c['trace_id'] for c in plan['cases']]:
        raise ValueError('sealed output mismatch')
    labels = read_json(ROOT/'results/p5_origin_diagnostic_v1/inputs/synthetic_labels.json')
    previous = read_json(ROOT/'results/p5_origin_diagnostic_v1/ft_run/diagnostic.json')
    previous_correct = {c['trace_id'] for c in previous['cases'] if c['correct'] is True}
    scored = []
    for key, row in rows.items():
        choice = classify(row['response']['answers'])
        scored.append(dict(trace_id=key, choice=choice, answers=row['response']['answers'],
                           correct=choice == labels[key] if key in labels else None,
                           gold=labels.get(key), latency_ms=row['latency_ms']))
    lost = [r['trace_id'] for r in scored if r['trace_id'] in previous_correct and not r['correct']]
    count = sum(r['correct'] is True for r in scored)
    metrics = dict(n=len(labels), correct=count, previous_correct=len(previous_correct),
                   regressions=lost, diagnostic_passed=count >= 10 and not lost,
                   mean_ms=sum(r['latency_ms'] for r in scored)/len(scored))
    write_jsonl(run/'diagnostic_cases.jsonl', scored)
    write_json(run/'diagnostic_metrics.json', metrics)
    print(json.dumps(metrics))
    for row in scored:
        print(json.dumps({k: row[k] for k in ('trace_id', 'choice', 'gold', 'correct')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'score'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path)
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare(args.output)
    else:
        score(args.plan, args.output)
