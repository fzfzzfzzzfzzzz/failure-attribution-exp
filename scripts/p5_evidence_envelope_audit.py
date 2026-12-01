"""Separate frozen-text decisions from historical execution-augmented controls."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from p5_pair_consistency import development_records
from p5_local_goal import extract
from p5_observation_position import observation_nodes, select
from p5_observation_pilot import clean


def run(output):
    _, records = development_records()
    by_id = {r['trace_id']: r for r in records}
    original_path = ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json'
    original = {r['trace_id']: r for r in read_json(original_path)['cases']}
    execution_path = ROOT/'results/p5_execution_witness_v1/inputs/plan.json'
    execution = read_json(execution_path)
    code_checks = []
    for job in execution['jobs']:
        r = by_id[job['trace_id']]
        state = r['path_request']['state']
        _, body, span = extract(state, job['step_id'])
        # This is coverage, not semantic equivalence: failing containment does not prove semantic information is absent.
        normalized_code = ''.join(clean('```cpp\n'+job['code']+'\n```').split())
        normalized_body = ''.join(clean(body).split())
        plan_text = original[job['trace_id']]['raw_steps'][0]['text']
        _, plan_body, _ = extract(state, 's0001')
        code_checks.append(dict(trace_id=job['trace_id'], step_id=job['step_id'],
            code_sha256=job['code_sha256'], original_code_exactly_in_frozen_body=job['code'] in body,
            cleaned_code_contained_in_cleaned_frozen_body=normalized_code in normalized_body,
            complete_raw_plan_contained_in_frozen_body=plan_text in plan_body,
            original_code_characters=len(job['code']), frozen_body_characters=len(body), span_audit=span))
    prior_path = ROOT/'results/p5_request_coverage_v1/comparison/decisions.jsonl'
    prior = {r['trace_id']: r for r in read_jsonl(prior_path)}
    position_path = ROOT/'results/p5_observation_position_v1/development/decisions.jsonl'
    previous = {r['trace_id']: r for r in read_jsonl(position_path)}
    features = {r['trace_id']: r for r in read_jsonl(ROOT/'results/p5_transport_v1/features/dev_features.jsonl')}
    pending = []
    for r in records:
        key = r['trace_id']
        base = r['base_answer']['choice']
        local = prior[key]['selected']['expanded_goal']
        state = r['path_request']['state'] if r['path_request'] else None
        pos = select(base, r['pool'], observation_nodes(state)) if r['route'] == 'review' else base
        strict_combo = local if local != base else pos
        choices = dict(p3_kev=base, fixed_text_local=local, fixed_text_position=pos, fixed_text_local_position=strict_combo,
                       augmented_i35=prior[key]['selected']['expanded_combined'],
                       augmented_i41=previous[key]['selected']['observation_combined'])
        if pos != previous[key]['selected']['first_observation']:
            raise ValueError('historical position control differs')
        pending.append(dict(trace_id=key, route=r['route'], selected=choices, state_sha256=digest(state)))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'decisions.jsonl', pending)
    write_json(output/'seal.json', dict(decisions_sha256=sha256_file(output/'decisions.jsonl'), source_sha256=sha256_file(__file__),
        execution_plan_sha256=sha256_file(execution_path), original_plan_sha256=sha256_file(original_path),
        local_decisions_sha256=sha256_file(prior_path), position_decisions_sha256=sha256_file(position_path)))
    from prepare_p3_pilot import selected_labels
    from p5_transport_calibrate import evaluate
    labels = selected_labels(set(by_id))
    rows = [{**r, 'framework': features[r['trace_id']]['framework']} for r in records]
    metrics, scored = {}, []
    for method in pending[0]['selected']:
        metrics[method], ss = evaluate(rows, {r['trace_id']: r['selected'][method] for r in pending}, labels)
        scored.extend({**r, 'method': method} for r in ss)
    report = dict(metrics=metrics, execution_code_coverage=code_checks, new_model_calls=0, new_program_runs=0, heldout_allowed=False,
        evidence_tiers=dict(fixed_text='Only the already frozen path text plus its baseline outputs and inferred paths.',
                            augmented='Includes I26 witnesses from full public raw programs and plan equations, generated probes and family-specific task relations; fixed root pool and graph do not imply identical overall information.'),
        scope='Retrospective information-envelope audit. Original results and thresholds are unchanged. Strict-text combination is a descriptive ablation, not a new prespecified algorithm result. The I64 frozen gate still compares against the stronger augmented controls and has not been relaxed.')
    write_jsonl(output/'scored.jsonl', scored)
    write_json(output/'metrics.json', report)
    print(json.dumps(dict(metrics=metrics, program_count=len(code_checks), full_code_exactly_present=sum(c['original_code_exactly_in_frozen_body'] for c in code_checks),
                          cleaned_full_code_present=sum(c['cleaned_code_contained_in_cleaned_frozen_body'] for c in code_checks)), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
