"""Matched full-view root selection control, pending a fresh origin mechanism gate."""
import argparse
import hashlib
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from p2_common import body_hash
from p5_pair_consistency import development_records
from p5_evidence_sensitivity import historical
from p5_replacement_rules import replacements
from p5_prefix_run import validate
from p5_context_pilot import sealed_run


GATE = ROOT/'results/p5_origin_confirmation_v1/comparison/metrics.json'


def sources():
    return {n: sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name, 'p5_pair_consistency.py', 'p5_evidence_sensitivity.py')}


def choose(answer, base):
    if answer is None:
        return base
    ps = sorted(answer['probabilities'].values(), reverse=True)
    return answer['choice'] if ps[0] >= .55 and ps[0]-ps[1] >= .15 else base


def prepare(output):
    _, rr = development_records()
    old, parents = historical()
    comparison_path = ROOT/'results/p5_observation_position_v1/development/decisions.jsonl'
    previous = {r['trace_id']: r for r in read_jsonl(comparison_path)}
    feature_path = ROOT/'results/p5_transport_v1/features/dev_features.jsonl'
    features = {r['trace_id']: r for r in read_jsonl(feature_path)}
    cases, records = [], []
    for i, r in enumerate(rr):
        key = r['trace_id']
        req = r['path_request']
        base = r['base_answer']['choice']
        controls = dict(p3_kev=base, excerpt_review=old[key]['excerpt'], native_origin=old[key]['proposal'],
                        native_path=choose(old[key]['review'], base),
                        i35_combined=previous[key]['selected']['expanded_combined'],
                        i41_position_combined=previous[key]['selected']['observation_combined'])
        record = {k: v for k, v in r.items() if k != 'path_request'}
        record.update(framework=features[key]['framework'], historical=controls, native_path_answer=old[key]['review'],
                      path_request_sha256=body_hash(req) if req else None, state_sha256=digest(req['state']) if req else None,
                      original_prompt_candidate_order=list(req['questions']['decisive_step']['criteria']) if req else None)
        records.append(record)
        if not req:
            continue
        if r['route'] != 'review' or set(req['questions']['decisive_step']['criteria']) != set(r['pool']):
            raise ValueError('frozen root candidate membership or route differs')
        for mode in (('direct', 'think') if i % 2 == 0 else ('think', 'direct')):
            current = {**req, 'model': 'qwen3.5-4b:'+mode}
            cases.append(dict(trace_id=key+'__'+mode, parent_id=key, mode=mode, request=current, request_sha256=body_hash(current),
                              original_request_sha256=body_hash(req), original_state_sha256=digest(req['state'])))
    if len(cases) != 34 or len(records) != 140:
        raise ValueError('frozen population differs')
    template = read_json(ROOT/'results/p5_prefix_v1/inputs/plan.json')
    p = {k: v for k, v in template.items() if k not in ('parent_plans', 'scope')}
    p.update(cases=cases, records=records, split='dev', source={**p['source'], **sources()},
             original_parent_seals=parents, controls_sha256=sha256_file(comparison_path), features_sha256=sha256_file(feature_path),
             mechanism_gate='I62 guarded_think must pass before activating the plan', primary='think_gated',
             decision=dict(probability=.55, margin=.15, protected_and_no_path='base'),
             budget_policy='If either matched mode cannot fit its declared total cap, execute neither mode for that trace and retain base in both; all 140 traces stay in evaluation.',
             scope='Model capability control on identical frozen root evidence/candidates/instructions. No new graph algorithm claim, no prompt polishing, no tuning, no new finetuning.')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'draft_plan.json', p)
    print(json.dumps(dict(records=len(records), planned_requests=len(cases), draft_sha256=sha256_file(output/'draft_plan.json'))))


def audit(path, output):
    from transformers import AutoTokenizer
    from p2_common import JsonChoiceGrammar
    from p5_reasoning_prompt import qwen_prompt
    from p5_prefix_readout import EARLY_STOP
    p = read_json(path)
    validate(p)
    mp = ROOT/'models/qwen_p2_manifest.json'
    if sha256_file(mp) != p['qwen_manifest_sha256']:
        raise ValueError('model manifest differs')
    manifest = read_json(mp)
    directory = ROOT/manifest['path']
    for f in manifest['files']:
        if f['file'] in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja') and sha256_file(directory/f['file']) != f['sha256']:
            raise ValueError('tokenizer differs')
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    fallbacks = set()
    all_cases = p['cases']
    for c in all_cases:
        prompt, ids = qwen_prompt(c['request'], tokenizer)
        grammar = JsonChoiceGrammar(tokenizer, list(c['request']['questions']['decisive_step']['criteria']), 32)
        maximum = len(ids)+max(map(len, grammar.paths.values()))
        if c['mode'] == 'think':
            maximum += 1024+len(tokenizer.encode(EARLY_STOP, add_special_tokens=False))
        c.update(input_tokens=len(ids), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), maximum_conditioned_tokens=maximum)
        if maximum > 4096:
            fallbacks.add(c['parent_id'])
    p.update(cases=[c for c in all_cases if c['parent_id'] not in fallbacks], budget_fallbacks=sorted(fallbacks),
             budget_audit=[{k: c[k] for k in ('trace_id', 'input_tokens', 'maximum_conditioned_tokens')} for c in all_cases])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'audited_plan.json', p)
    print(json.dumps(dict(actual_planned_requests=len(p['cases']), budget_fallbacks=sorted(fallbacks),
                          max_conditioned=max(c['maximum_conditioned_tokens'] for c in p['cases']), audited_sha256=sha256_file(output/'audited_plan.json'))))


def activate(path, output):
    gate = read_json(GATE)
    if not gate['development_extension_allowed'] or gate['primary'] != 'guarded_think':
        raise ValueError('fresh origin gate failed; root control not activated')
    p = read_json(path)
    validate(p)
    p['mechanism_gate_sha256'] = sha256_file(GATE)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'plan.json', p)
    print(json.dumps(dict(calls=len(p['cases']), plan_sha256=sha256_file(output/'plan.json'))))


def score(path, run, output):
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    p = read_json(path)
    validate(p)
    if sha256_file(GATE) != p['mechanism_gate_sha256'] or not read_json(GATE)['development_extension_allowed']:
        raise ValueError('mechanism gate changed or failed')
    status, raw = sealed_run(run)
    if status['plan_sha256'] != sha256_file(path) or list(raw) != [c['trace_id'] for c in p['cases']]:
        raise ValueError('complete sealed root control missing')
    pending = []
    for r in p['records']:
        key = r['trace_id']
        base = r['base_answer']['choice']
        selected = r['historical'].copy()
        answers = {}
        for mode in ('direct', 'think'):
            response = raw.get(key+'__'+mode, {}).get('response')
            a = response['answers']['decisive_step'] if response and response['valid_output'] else None
            selected[mode+'_raw'] = a['choice'] if a else base
            selected[mode+'_gated'] = choose(a, base)
            answers[mode] = a
        pending.append(dict(trace_id=key, selected=selected, answers=answers, route=r['route'], budget_fallback=key in p['budget_fallbacks']))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'decisions.jsonl', pending)
    write_json(output/'seal.json', dict(decisions_sha256=sha256_file(output/'decisions.jsonl'), plan_sha256=sha256_file(path), prediction_sha256=status['prediction_sha256']))
    labels = selected_labels({r['trace_id'] for r in p['records']})
    metrics, scored = {}, []
    for m in pending[0]['selected']:
        metrics[m], ss = evaluate(p['records'], {r['trace_id']: r['selected'][m] for r in pending}, labels)
        scored.extend({**r, 'method': m} for r in ss)
    main = metrics['think_gated']
    controls = ('p3_kev', 'excerpt_review', 'i35_combined', 'i41_position_combined')
    allowed = main['harmed'] == 0 and all(main['step'] > metrics[c]['step'] and main['joint'] >= metrics[c]['joint'] for c in controls)
    report = dict(metrics=metrics, primary='think_gated', heldout_allowed=allowed, actual_model_requests=len(raw),
        budget_fallbacks=p['budget_fallbacks'], mean_added_ms_per_development_trace={mode: sum(r['latency_ms'] for k, r in raw.items() if k.endswith('__'+mode))/140 for mode in ('direct', 'think')},
        peak_allocated_mib=max(r['response']['measurement']['peak_vram_mb'] for r in raw.values()),
        scope='Model capability diagnostic on repeatedly used development data. Full historical costs remain. Raw controls do not replace the registered gated primary; not a new graph algorithm.')
    write_jsonl(output/'scored.jsonl', scored)
    write_json(output/'metrics.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('prepare', 'audit', 'activate', 'score'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--plan', type=Path)
    p.add_argument('--run', type=Path)
    a = p.parse_args()
    if a.phase == 'prepare':
        prepare(a.output)
    elif a.phase == 'audit':
        audit(a.plan, a.output)
    elif a.phase == 'activate':
        activate(a.plan, a.output)
    else:
        score(a.plan, a.run, a.output)
