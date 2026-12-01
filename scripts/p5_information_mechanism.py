"""Information-demand mechanism, with separate class-merging and criterion controls."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_information_demand import request
from p5_operational_goal import event, metrics
from p5_fixed_requests import validate as nv
from p5_slots_run import validate as qv
from p5_context_pilot import sealed_run


GATES = {
    'fresh48': dict(correct=44, per_class=dict(valid=22, changed=10, unclear=10)),
    'new48': dict(correct=44, per_class=dict(valid=20, changed=10, unclear=10)),
    'old40': dict(correct=36, per_class=dict(valid=16, changed=8, unclear=8)),
    'fresh36': dict(correct=33, per_class=dict(valid=10, changed=10, unclear=10)),
}


def source():
    return {n: sha256_file(ROOT/'scripts'/n) for n in
            (Path(__file__).name, 'p5_information_demand.py', 'p5_demand_reader.py', 'p5_operational_goal.py')}


def prepare(output):
    author = ROOT/'research/fixtures/p5_information_demand_v1.json'
    families = read_json(author)
    if len(families) != 12:
        raise ValueError('expected 12 new task families')
    public, labels = [], {}
    for i, row in enumerate(families):
        for j, role in enumerate(('direct', 'input', 'changed', 'unclear')):
            key = f'info_{i*4+j+1:03d}'
            labels[key] = 'valid' if role in ('direct', 'input') else role
            public.append(dict(trace_id=key, cohort='fresh48', family=row['family'],
                               task=row.get('unclear_task', row['task']) if role == 'unclear' else row['task'],
                               earlier=row['earlier'], current=row[role]))
    parents = {}
    for directory in ('p5_demand_mechanism_v1', 'p5_event_confirmation_v1'):
        root = ROOT/'results'/directory
        fixture = read_json(root/'public_fixture.json')
        ll = read_json(root/'local_labels.json')
        parents[directory] = dict(public_sha256=sha256_file(root/'public_fixture.json'), labels_sha256=sha256_file(root/'local_labels.json'))
        for row in fixture:
            key = row['trace_id']
            if key in labels:
                raise ValueError('mechanism identifier collision')
            labels[key] = 'valid' if ll[key] in ('direct', 'subtask') else ll[key]
            public.append({**row, 'cohort': row.get('cohort', 'fresh36')})
    if len(public) != 172:
        raise ValueError('compatibility population changed')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'public_fixture.json', public)
    write_json(output/'local_labels.json', labels)
    encoder = Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    nc, qc = [], []
    arms = ('prior_four', 'merged_three', 'information')
    for i, c in enumerate(public):
        na = arms[i % 3:]+arms[:i % 3] if c['cohort'] == 'fresh48' else ('information',)
        for arm in na:
            req = request(c['task'], c['current'], c['earlier'], arm)
            n = encoder.count_request(req)
            if n > 4096:
                raise ValueError('mechanism input exceeds original cap')
            nc.append(dict(trace_id=c['trace_id']+'__'+arm, original_id=c['trace_id'], cohort=c['cohort'], arm=arm,
                           request=req, request_sha256=body_hash(req), input_tokens=n))
        req = request(c['task'], c['current'], c['earlier'], 'information', 'qwen3.5-4b:direct')
        qc.append(dict(trace_id=c['trace_id'], cohort=c['cohort'], request=req, request_sha256=body_hash(req)))
    for model, cases, dest in [('native', nc, 'native_inputs'), ('qwen', qc, 'qwen_draft')]:
        parent = read_json(ROOT/f'results/p5_event_confirmation_v1/{model}_inputs/plan.json')
        p = {**parent, 'cases': cases, 'source': {**parent['source'], **source()},
             'public_fixture_sha256': sha256_file(output/'public_fixture.json'),
             'scope': 'Information-demand compatibility diagnostic; explicit prompt/class controls. No benchmark reference answers, attribution labels or fabricated facts in inference.'}
        (output/dest).mkdir()
        write_json(output/dest/('plan.json' if model == 'native' else 'draft_plan.json'), p)
    write_json(output/'freeze.json', dict(source=source(), parents=parents, authoring_sha256=sha256_file(author),
        public_sha256=sha256_file(output/'public_fixture.json'), local_labels_sha256=sha256_file(output/'local_labels.json'),
        gates=GATES, primary='native_information', qwen_control='qwen_information',
        rule='Three directly predicted actions; no probability alias summation for information arm. Earlier context does not override task. No benchmark decisions in this phase.',
        scope='New difficult relational/task-demand families plus 124 prior compatibility cases. Synthetic component gate only; real training/development transfer must be separately frozen.'))
    print(json.dumps(dict(native_calls=len(nc), qwen_requests=len(qc), max_native_tokens=max(c['input_tokens'] for c in nc),
                          native_plan_sha256=sha256_file(output/'native_inputs/plan.json'))))


def score(root, output):
    f = read_json(root/'freeze.json')
    if f['source'] != source() or f['gates'] != GATES or sha256_file(root/'public_fixture.json') != f['public_sha256']:
        raise ValueError('frozen mechanism differs')
    raw, seals = {}, {}
    for model, validator in [('native', nv), ('qwen', qv)]:
        path = root/f'{model}_inputs/plan.json'
        p = read_json(path)
        validator(p)
        status, rows = sealed_run(root/f'{model}_run')
        if status['plan_sha256'] != sha256_file(path) or list(rows) != [c['trace_id'] for c in p['cases']]:
            raise ValueError('complete run seal missing')
        raw[model] = rows
        seals[model] = dict(plan_sha256=sha256_file(path), prediction_sha256=status['prediction_sha256'])
    pending = []
    for c in read_json(root/'public_fixture.json'):
        key = c['trace_id']
        n = raw['native'][key+'__information']['response']['answers']['fidelity']
        q = raw['qwen'][key]['response']['answers']['decisive_step']
        answers = dict(native_information=n, qwen_information=q)
        if c['cohort'] == 'fresh48':
            prior = raw['native'][key+'__prior_four']['response']['answers']['fidelity']
            answers['native_prior_four_event'] = event(prior)
            answers['native_merged_three'] = raw['native'][key+'__merged_three']['response']['answers']['fidelity']
        pending.append(dict(trace_id=key, cohort=c['cohort'], answers=answers))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'decisions.jsonl', pending)
    write_json(output/'seal.json', dict(decisions_sha256=sha256_file(output/'decisions.jsonl'), parent_seals=seals,
                                       freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(root/'local_labels.json') != f['local_labels_sha256']:
        raise ValueError('diagnostic labels differ')
    labels = read_json(root/'local_labels.json')
    result = {}
    for cohort, gate in GATES.items():
        rows = [r for r in pending if r['cohort'] == cohort]
        result[cohort] = {m: metrics([r['trace_id'] for r in rows], {r['trace_id']: r['answers'][m] for r in rows}, labels, gate)
                          for m in rows[0]['answers']}
    report = dict(metrics=result, primary=f['primary'],
                  development_extension_allowed=all(result[c][f['primary']]['passed'] for c in GATES),
                  qwen_control_passed=all(result[c]['qwen_information']['passed'] for c in GATES),
                  actual_native_calls=len(raw['native']), actual_qwen_requests=len(raw['qwen']),
                  actual_qwen_forwards=sum(r['response']['usage']['candidate_forwards'] for r in raw['qwen'].values()),
                  mean_information_ms={m: sum(r['latency_ms'] for k, r in rr.items() if m == 'qwen' or k.endswith('__information'))/172 for m, rr in raw.items()},
                  phase_peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for rr in raw.values() for r in rr.values()),
                  source=source(), scope='Actual sequential diagnostic phases; time excludes loading/switching. Not attribution accuracy or a graph algorithm validation.')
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
