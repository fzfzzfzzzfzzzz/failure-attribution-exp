"""Fixed demand criterion with bounded reasoning; fresh and compatibility mechanisms."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_demand_reader import request
from p5_operational_goal import event, guarded, metrics
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate as nv
from p5_prefix_run import validate as qv

GATES = {
    'fresh36': dict(correct=33, per_class=dict(valid=10, changed=10, unclear=10)),
    'new48': dict(correct=44, per_class=dict(valid=20, changed=10, unclear=10)),
    'old40': dict(correct=36, per_class=dict(valid=16, changed=8, unclear=8)),
}
PRIOR = ROOT/'results/p5_demand_mechanism_v1'


def sources():
    return {n: sha256_file(ROOT/'scripts'/n) for n in (
        Path(__file__).name, 'p5_demand_reader.py', 'p5_task_fidelity.py', 'p5_operational_goal.py')}


def prepare(output):
    author = ROOT/'research/fixtures/p5_goal_prefix_confirmation_v1.json'
    families = read_json(author)
    if len(families) != 12:
        raise ValueError('fresh family count differs')
    public, labels = [], {}
    for i, row in enumerate(families):
        if not {'task', 'earlier', 'valid', 'changed', 'unclear'} <= set(row):
            raise ValueError('authoring schema differs')
        if set(row) - {'task', 'earlier', 'valid', 'changed', 'unclear', 'valid_task', 'changed_task'}:
            raise ValueError('unexpected fixture fields')
        for j, label in enumerate(('valid', 'changed', 'unclear')):
            key = f'goal_think_{i*3+j+1:03d}'
            public.append(dict(trace_id=key, cohort='fresh36', task=row.get(label+'_task', row['task']),
                               earlier=row['earlier'], current=row[label]))
            labels[key] = label
    old_freeze = read_json(PRIOR/'local_freeze.json')
    if sha256_file(PRIOR/'public_fixture.json') != old_freeze['public_fixture_sha256']:
        raise ValueError('old public fixture changed')
    public.extend(read_json(PRIOR/'public_fixture.json'))
    prior_status, prior_raw = sealed_run(PRIOR/'native_run')
    prior_plan = read_json(PRIOR/'native_inputs/plan.json')
    nv(prior_plan)
    if prior_status['plan_sha256'] != sha256_file(PRIOR/'native_inputs/plan.json'):
        raise ValueError('old native plan mismatch')
    old_cases = {c['trace_id']: c for c in prior_plan['cases']}
    encoder = Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    nc, qc = [], []
    for i, c in enumerate(public):
        req = request(c['task'], c['current'], c['earlier'], 'demand_context')
        if c['cohort'] == 'fresh36':
            count = encoder.count_request(req)
            if count > 4096:
                raise ValueError('native budget exceeded')
            nc.append(dict(trace_id=c['trace_id'], request=req, request_sha256=body_hash(req), input_tokens=count))
        else:
            old_key = c['trace_id']+'__demand_context'
            if req != old_cases[old_key]['request'] or old_key not in prior_raw:
                raise ValueError('cached native request not identical')
        for mode in (('direct', 'think') if i % 2 == 0 else ('think', 'direct')):
            qr = request(c['task'], c['current'], c['earlier'], 'demand_context', 'qwen3.5-4b:'+mode)
            qc.append(dict(trace_id=c['trace_id']+'__'+mode, original_id=c['trace_id'], cohort=c['cohort'],
                           mode=mode, request=qr, request_sha256=body_hash(qr)))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'public_fixture.json', public)
    write_json(output/'local_labels.json', labels)
    np = {**prior_plan, 'cases': nc, 'source': {**prior_plan['source'], **sources()},
          'public_fixture_sha256': sha256_file(output/'public_fixture.json')}
    parent = read_json(ROOT/'results/p5_prefix_v1/inputs/plan.json')
    qp = {k: v for k, v in parent.items() if k not in ('cases', 'source', 'parent_plans', 'scope')}
    qp.update(cases=qc, source={**parent['source'], **sources()},
              public_fixture_sha256=sha256_file(output/'public_fixture.json'),
              scope='Unchanged I56 demand_context criterion. Direct full-JSON versus fixed-1024 thinking, no prompt revision. New 36 author mechanisms plus 88 compatibility cases. No benchmark labels.')
    for name, p in [('native_inputs', np), ('qwen_draft', qp)]:
        (output/name).mkdir()
        write_json(output/name/('plan.json' if name == 'native_inputs' else 'draft_plan.json'), p)
    write_json(output/'freeze.json', dict(source=sources(), authoring_sha256=sha256_file(author),
        public_sha256=sha256_file(output/'public_fixture.json'), local_labels_sha256=sha256_file(output/'local_labels.json'),
        prior_labels_sha256=old_freeze['local_labels_sha256'], prior_native_plan_sha256=prior_status['plan_sha256'],
        prior_native_prediction_sha256=prior_status['prediction_sha256'], gates=GATES, primary='guarded_think',
        rule='Operational valid is direct+subtask. Native four-class unclear argmax vetoes to unclear, otherwise take thinking event argmax. No fitted thresholds or synthetic probabilities.',
        scope='Compute/interface control, not a new graph algorithm. Existing four-class failures unchanged. 36 new examples authored after earlier failures; 88 old cases are compatibility only.'))
    print(json.dumps(dict(native_calls=len(nc), reused_native_calls=88, qwen_calls=len(qc),
                          native_plan_sha256=sha256_file(output/'native_inputs/plan.json'))))


def score(root, output):
    f = read_json(root/'freeze.json')
    if f['source'] != sources() or f['gates'] != GATES or sha256_file(root/'public_fixture.json') != f['public_sha256']:
        raise ValueError('confirmation freeze changed')
    raw, seals = {}, {}
    for model, validator in [('native', nv), ('qwen', qv)]:
        path = root/f'{model}_inputs/plan.json'
        p = read_json(path)
        validator(p)
        status, rows = sealed_run(root/f'{model}_run')
        if status['plan_sha256'] != sha256_file(path) or list(rows) != [c['trace_id'] for c in p['cases']]:
            raise ValueError('complete sealed confirmation missing')
        raw[model] = rows
        seals[model] = dict(plan_sha256=sha256_file(path), prediction_sha256=status['prediction_sha256'])
    prior_status, old = sealed_run(PRIOR/'native_run')
    if prior_status['plan_sha256'] != f['prior_native_plan_sha256'] or prior_status['prediction_sha256'] != f['prior_native_prediction_sha256']:
        raise ValueError('old native seal changed')
    pending = []
    for c in read_json(root/'public_fixture.json'):
        key = c['trace_id']
        n = (raw['native'][key] if c['cohort'] == 'fresh36' else old[key+'__demand_context'])['response']['answers']['fidelity']
        answers = {'native': event(n)}
        for mode in ('direct', 'think'):
            response = raw['qwen'][key+'__'+mode]['response']
            q = response['answers']['decisive_step'] if response['valid_output'] else None
            answers[mode] = event(q) if q else dict(choice=None, probabilities={})
            answers['guarded_'+mode] = guarded(n, q) if q else dict(choice=None, probabilities={})
        pending.append(dict(trace_id=key, cohort=c['cohort'], answers=answers, native_unclear_veto=n['choice'] == 'unclear'))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'decisions.jsonl', pending)
    write_json(output/'seal.json', dict(decisions_sha256=sha256_file(output/'decisions.jsonl'), parent_seals=seals, freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(root/'local_labels.json') != f['local_labels_sha256'] or sha256_file(PRIOR/'local_labels.json') != f['prior_labels_sha256']:
        raise ValueError('labels changed')
    labels = {**read_json(root/'local_labels.json'), **{k: 'valid' if v in ('direct', 'subtask') else v for k, v in read_json(PRIOR/'local_labels.json').items()}}
    result = {}
    for cohort, gate in GATES.items():
        rr = [r for r in pending if r['cohort'] == cohort]
        result[cohort] = {m: metrics([r['trace_id'] for r in rr], {r['trace_id']: r['answers'][m] for r in rr}, labels, gate) for m in pending[0]['answers']}
    report = dict(metrics=result, primary=f['primary'], development_extension_allowed=all(result[c][f['primary']]['passed'] for c in result),
        actual_new_native_calls=len(raw['native']), reused_native_calls=88, actual_qwen_calls=len(raw['qwen']),
        mean_native_ms=sum(r['latency_ms'] for r in raw['native'].values())/36,
        mean_qwen_ms={mode: sum(r['latency_ms'] for k, r in raw['qwen'].items() if k.endswith('__'+mode))/124 for mode in ('direct', 'think')},
        phase_peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for rr in raw.values() for r in rr.values()),
        scope=f['scope'], source=sources())
    write_jsonl(output/'scored.jsonl', [{**r, 'label': labels[r['trace_id']]} for r in pending])
    write_json(output/'metrics.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare', 'score'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--root', type=Path)
    a = p.parse_args()
    if a.phase == 'prepare':
        prepare(a.output)
    else:
        score(a.root, a.output)
