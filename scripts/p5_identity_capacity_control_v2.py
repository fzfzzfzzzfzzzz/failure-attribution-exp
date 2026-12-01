"""Paired direct/thinking 4B/9B control on the frozen two-error identity mechanisms."""
import argparse
import hashlib
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file
from p2_common import body_hash
from p5_context_pilot import sealed_run
from p5_prefix_run import validate
from p5_capacity9b_engine import paired_request, REVISION
from p5_reasoning_sampling import sampler_seed
from p5_identity_survival import GATE

PARENT = ROOT / 'results/p5_identity_survival_v1'
TEMPLATE = ROOT / 'results/p5_prefix_v1/inputs/plan.json'
PRIMARY = 'qwen9b_think'


def sources():
    return {n: sha256_file(ROOT / 'scripts' / n) for n in (
        Path(__file__).name, 'p5_identity_survival.py', 'p5_capacity9b_engine.py',
        'p5_capacity9b_control.py', 'serve_qwen_capacity9b.py',
        'p5_prefix_run_capacity9b.py', 'p5_root_prefix_control.py')}


def prepare(root):
    parent = read_json(PARENT / 'inputs/plan.json')
    status, raw = sealed_run(PARENT / 'run')
    if status['plan_sha256'] != sha256_file(PARENT / 'inputs/plan.json'):
        raise ValueError('native parent not sealed')
    cases = []
    for i, old in enumerate(c for c in parent['cases'] if c['kind'] == 'root'):
        if old['trace_id'] not in raw:
            raise ValueError('native root control missing')
        for mode in (('direct', 'think') if i % 2 == 0 else ('think', 'direct')):
            req = dict(model='qwen3.5-4b:' + mode, state=old['request']['state'],
                       questions={'decisive_step': old['request']['questions']['source']})
            cases.append(dict(trace_id=old['parent_id'] + '__' + mode,
                parent_id=old['parent_id'], mode=mode, request=req,
                request_sha256=body_hash(req), native_request_sha256=old['request_sha256']))
    if len(cases) != 64:
        raise ValueError('fixed root mechanism population differs')
    template = read_json(TEMPLATE); validate(template)
    plan = {k: v for k, v in template.items() if k not in ('cases', 'parent_plans', 'scope')}
    plan.update(cases=cases, source={**template['source'], **sources()},
        primary=PRIMARY, mechanism_gate='Capacity diagnostic; no real-log or heldout promotion from these reused mechanisms.',
        scope='Frozen I72 root state, question, candidate order; only API question key renamed to decisive_step. Both direct and fixed1024 thinking at 4B and 9B. No prompt changes after either model result. Same4096 cap. Reused mechanisms are not fresh confirmation.')
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'draft4b.json', plan)
    paths = [TEMPLATE, PARENT / 'inputs/plan.json', PARENT / 'run/predictions.jsonl',
             PARENT / 'run/status.json', PARENT / 'public_fixture.json', PARENT / 'local_labels.json']
    write_json(root / 'freeze.json', dict(source=sources(), parents={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths},
        primary=PRIMARY, root_gate={k: GATE[k] for k in ('root_correct', 'root_minimum_per_class',
            'maximum_root_regressions', 'maximum_false_certain_unknown')},
        scoring='Seal both 64-call runs and all four decision sets before loading the separate authored mechanism labels. No choosing a better prefix or prompt.',
        scope=plan['scope'], interpretation='A capacity or thinking gain diagnoses the reader, not a new graph algorithm; all model-size, architecture-width and checkpoint differences remain. Passing permits only separately frozen fresh mechanism confirmation. No benchmark heldout authorized by this diagnostic.'))
    print(json.dumps(dict(calls_per_model=64, freeze_sha256=sha256_file(root / 'freeze.json'))))


def check(root):
    f = read_json(root / 'freeze.json')
    if f['source'] != sources():
        raise ValueError('frozen source changed')
    for path, value in f['parents'].items():
        if sha256_file(ROOT / path) != value:
            raise ValueError('frozen parent changed: ' + path)
    return f


def audit4b(root):
    from p5_root_prefix_control import audit
    check(root)
    audit(root / 'draft4b.json', root / 'audit4b')
    plan = read_json(root / 'audit4b/audited_plan.json')
    if plan['budget_fallbacks'] or len(plan['cases']) != 64:
        raise ValueError('fixed mechanisms exceed budget; no truncation permitted')
    (root / 'qwen4b_inputs').mkdir()
    write_json(root / 'qwen4b_inputs/plan.json', plan)
    cases = []
    for c in plan['cases']:
        req = {**c['request'], 'model': c['request']['model'].replace('qwen3.5-4b:', 'qwen3.5-9b:')}
        if paired_request(req) != c['request']:
            raise ValueError('paired public request differs')
        cases.append({**c, 'request': req, 'request_sha256': body_hash(req),
            'paired_4b_request_sha256': c['request_sha256'], 'paired_sampler_seed': sampler_seed(c['request']),
            'paired_prompt_sha256': c['prompt_sha256'], 'paired_input_tokens': c['input_tokens']})
    new = {**plan, 'cases': cases, 'qwen_revision': REVISION, 'qwen_manifest_sha256': None}
    write_json(root / 'draft9b.json', new)
    print(json.dumps(dict(plan4b_sha256=sha256_file(root / 'qwen4b_inputs/plan.json'),
        draft9b_sha256=sha256_file(root / 'draft9b.json'))))


def audit9b(root):
    from p5_capacity9b_control import audit
    check(root)
    audit(root / 'draft9b.json', root / 'qwen9b_inputs')


def score(root, output):
    f = check(root); runs = {}; plans = {}; statuses = {}
    for size in ('4b', '9b'):
        p = root / f'qwen{size}_inputs/plan.json'
        plans[size] = read_json(p); validate(plans[size])
        statuses[size], runs[size] = sealed_run(root / f'qwen{size}_run')
        if statuses[size]['plan_sha256'] != sha256_file(p) or list(runs[size]) != [c['trace_id'] for c in plans[size]['cases']]:
            raise ValueError('both complete matched runs required before scoring')
    _, native = sealed_run(PARENT / 'run')
    rows = []
    for fixture in read_json(PARENT / 'public_fixture.json'):
        key = fixture['trace_id']; choices = dict(native_direct=native[key + '__root']['response']['answers']['source']['choice'])
        answers = {}
        for mode in ('direct', 'think'):
            a = runs['4b'][key + '__' + mode]['response']; b = runs['9b'][key + '__' + mode]['response']
            if a['prompt_sha256'] != b['prompt_sha256'] or a['usage']['input_tokens'] != b['usage']['input_tokens']:
                raise ValueError('model-size prompts are not matched')
            if b['model'] != 'qwen3.5-9b' or b['provenance']['model_revision'] != REVISION:
                raise ValueError('actual 9B identity differs')
            if mode == 'think' and a['valid_output'] and b['valid_output'] and a['sampling'] != b['sampling']:
                raise ValueError('paired sampler differs')
            for size, response in (('4b', a), ('9b', b)):
                method = f'qwen{size}_{mode}'
                answer = response['answers']['decisive_step'] if response['valid_output'] else None
                choices[method] = answer['choice'] if answer else 'unclear'
                answers[method] = answer
        rows.append(dict(trace_id=key, family=fixture['family'], choices=choices, answers=answers))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / 'decisions.jsonl', rows)
    write_json(output / 'seal.json', dict(decisions_sha256=sha256_file(output / 'decisions.jsonl'),
        predictions={k: v['prediction_sha256'] for k, v in statuses.items()},
        freeze_sha256=sha256_file(root / 'freeze.json'), authored_labels_read=False))
    labels = read_json(PARENT / 'local_labels.json')
    scored = [{**r, 'label': labels[r['trace_id']]['source']} for r in rows]; metrics = {}
    gate = f['root_gate']
    for method in rows[0]['choices']:
        per = {c: sum(r['label'] == c and r['choices'][method] == c for r in scored) for c in ('s0001', 's0002', 's0003', 'unclear')}
        regress = sum(r['choices']['native_direct'] == r['label'] and r['choices'][method] != r['label'] for r in scored)
        false = sum(r['label'] == 'unclear' and r['choices'][method] != 'unclear' for r in scored)
        metrics[method] = dict(n=32, correct=sum(per.values()), per_class=per,
            native_correct_regressions=regress, false_certain_unknown=false,
            passed=sum(per.values()) >= gate['root_correct'] and min(per.values()) >= gate['root_minimum_per_class']
                and regress <= gate['maximum_root_regressions'] and false <= gate['maximum_false_certain_unknown'])
    cost = {f'qwen{size}_{mode}': dict(calls=32,
        total_ms=sum(r['latency_ms'] for k, r in run.items() if k.endswith('__' + mode)),
        mean_ms=sum(r['latency_ms'] for k, r in run.items() if k.endswith('__' + mode)) / 32,
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for k, r in run.items() if k.endswith('__' + mode)))
        for size, run in runs.items() for mode in ('direct', 'think')}
    report = dict(primary=PRIMARY, metrics=metrics, cost=cost, actual_new_calls=sum(map(len, runs.values())),
        fresh_mechanism_confirmation_allowed=metrics[PRIMARY]['passed'], heldout_allowed=False,
        scope=f['scope'], interpretation=f['interpretation'])
    write_jsonl(output / 'scored.jsonl', scored); write_json(output / 'metrics.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare', 'audit4b', 'audit9b', 'score'))
    p.add_argument('--root', type=Path, required=True); p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.phase == 'prepare': prepare(a.root)
    elif a.phase == 'audit4b': audit4b(a.root)
    elif a.phase == 'audit9b': audit9b(a.root)
    else: score(a.root, a.output)
