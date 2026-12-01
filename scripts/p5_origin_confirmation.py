"""Fresh held-out mechanism families for fixed-budget origin readout, not benchmark tests."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p5_fixed_requests import validate as nv
from p5_prefix_run import validate as qv
from p5_context_pilot import sealed_run


CLASSES = ('introduced', 'propagated', 'corrected', 'unclear')
GATE = dict(correct=44, minimum_per_class=10, maximum_native_regressions=1, maximum_false_introduced=1)


def source():
    return {Path(__file__).name: sha256_file(__file__)}


def prepare(output):
    prior = ROOT/'results/p5_origin_prefix_v1/comparison/metrics.json'
    if not read_json(prior)['fresh_confirmation_allowed']:
        raise ValueError('old origin mechanism did not pass')
    author = ROOT/'research/fixtures/p5_origin_confirmation_v1.json'
    families = read_json(author)
    if len(families) != 12 or any(set(r) != {'family', 'task', *CLASSES} for r in families):
        raise ValueError('new mechanism schema differs')
    qp = read_json(ROOT/'results/p5_origin_prefix_v1/inputs/plan.json')
    question = qp['cases'][0]['request']['questions']['decisive_step']
    public, labels, nc, qc = [], {}, [], []
    encoder = Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    for i, row in enumerate(families):
        for j, label in enumerate(CLASSES):
            key = f'origin_confirm_{i*4+j+1:03d}'
            before, after = row[label]
            state = 'Task:\n'+row['task']+'\n\nObserved trajectory:\ns0001 Planner: '+before+'\ns0002 Worker: '+after
            public.append(dict(trace_id=key, family=row['family'], state=state))
            labels[key] = label
            req = dict(model='kev-4b', state=state, questions={'error_origin': question})
            n = encoder.count_request(req)
            if n > 4096:
                raise ValueError('native input exceeds cap')
            nc.append(dict(trace_id=key, request=req, request_sha256=body_hash(req), input_tokens=n))
            for mode in (('direct', 'think') if (i*4+j) % 2 == 0 else ('think', 'direct')):
                req = dict(model='qwen3.5-4b:'+mode, state=state, questions={'decisive_step': question})
                qc.append(dict(trace_id=key+'__'+mode, original_id=key, mode=mode, request=req, request_sha256=body_hash(req)))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'public_fixture.json', public)
    write_json(output/'local_labels.json', labels)
    nparent = read_json(ROOT/'results/p5_event_confirmation_v1/native_inputs/plan.json')
    np = {**nparent, 'cases': nc, 'source': {**nparent['source'], **source()}, 'public_fixture_sha256': sha256_file(output/'public_fixture.json')}
    qp = {k: v for k, v in qp.items() if k not in ('local_labels_sha256', 'native_prediction_sha256', 'origin_parent_plan_sha256', 'gate')}
    qp.update(cases=qc, source={**qp['source'], **source()}, public_fixture_sha256=sha256_file(output/'public_fixture.json'),
              scope='Fresh 48-case origin mechanism confirmation. Same original 4-class criterion and fixed-1024 readout, no benchmark labels or reference answers.')
    for folder, p in [('native_inputs', np), ('qwen_draft', qp)]:
        (output/folder).mkdir()
        write_json(output/folder/('plan.json' if folder == 'native_inputs' else 'draft_plan.json'), p)
    write_json(output/'freeze.json', dict(source=source(), authoring_sha256=sha256_file(author), public_sha256=sha256_file(output/'public_fixture.json'),
        local_labels_sha256=sha256_file(output/'local_labels.json'), previous_gate_sha256=sha256_file(prior), gate=GATE,
        criterion_sha256=__import__('hashlib').sha256(json.dumps(question, sort_keys=True).encode()).hexdigest(), primary='guarded_think',
        rule='Native four-class unclear argmax vetoes to unclear. Otherwise use fixed-1024 thinking choice. No score fusion or fitted thresholds.',
        scope='New author-defined mechanism families. Independent of attribution labels but designed after earlier failures; not benchmark generalization. No root candidate, route or evidence changes.'))
    print(json.dumps(dict(native_calls=len(nc), qwen_calls=len(qc), max_native_tokens=max(c['input_tokens'] for c in nc),
                          native_plan_sha256=sha256_file(output/'native_inputs/plan.json'))))


def score(root, output):
    f = read_json(root/'freeze.json')
    if f['source'] != source() or f['gate'] != GATE or sha256_file(root/'public_fixture.json') != f['public_sha256']:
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
    pending = []
    for c in read_json(root/'public_fixture.json'):
        key = c['trace_id']
        native = raw['native'][key]['response']['answers']['error_origin']['choice']
        choices = dict(native=native)
        for mode in ('direct', 'think'):
            r = raw['qwen'][key+'__'+mode]['response']
            choices[mode] = r['answers']['decisive_step']['choice'] if r['valid_output'] else None
        choices['guarded_think'] = 'unclear' if native == 'unclear' else choices['think']
        pending.append(dict(trace_id=key, family=c['family'], choices=choices, native_unclear_veto=native == 'unclear'))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'decisions.jsonl', pending)
    write_json(output/'seal.json', dict(decisions_sha256=sha256_file(output/'decisions.jsonl'), parent_seals=seals, freeze_sha256=sha256_file(root/'freeze.json')))
    if sha256_file(root/'local_labels.json') != f['local_labels_sha256']:
        raise ValueError('confirmation labels changed')
    labels = read_json(root/'local_labels.json')
    scored = [{**r, 'label': labels[r['trace_id']]} for r in pending]
    result = {}
    for method in pending[0]['choices']:
        per = {k: sum(r['label'] == k and r['choices'][method] == k for r in scored) for k in CLASSES}
        regression = [r['trace_id'] for r in scored if r['choices']['native'] == r['label'] and r['choices'][method] != r['label']]
        false_introduced = [r['trace_id'] for r in scored if r['label'] != 'introduced' and r['choices'][method] == 'introduced']
        result[method] = dict(n=48, correct=sum(per.values()), per_class=per, native_regressions=regression, false_introduced=false_introduced,
                              passed=sum(per.values()) >= GATE['correct'] and min(per.values()) >= GATE['minimum_per_class']
                              and len(regression) <= GATE['maximum_native_regressions'] and len(false_introduced) <= GATE['maximum_false_introduced'])
    curves = {str(b): sum(raw['qwen'][r['trace_id']+'__think']['response'].get('readouts', {}).get(str(b), {}).get('answer', {}).get('choice') == r['label'] for r in scored)
              for b in (0, 128, 512, 1024)}
    report = dict(metrics=result, primary=f['primary'], development_extension_allowed=result[f['primary']]['passed'],
        descriptive_prefix_correct=curves, actual_native_calls=len(raw['native']), actual_qwen_calls=len(raw['qwen']),
        mean_native_ms=sum(r['latency_ms'] for r in raw['native'].values())/48,
        mean_qwen_ms={mode: sum(r['latency_ms'] for k, r in raw['qwen'].items() if k.endswith('__'+mode))/48 for mode in ('direct', 'think')},
        phase_peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for rr in raw.values() for r in rr.values()),
        source=source(), scope='Component mechanism confirmation only. Actual control costs included; fixed total input cap 4096, primary reasoning 1024. No calibrated uncertainty or causal guarantee.')
    write_jsonl(output/'scored.jsonl', scored)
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
