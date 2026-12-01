"""Score frozen I122 by occurrence identity; equal content can occur in many cases."""
import argparse
import json
from pathlib import Path
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_native_pairing_control import verify, LABELS
from p5_native_pairing import ARMS, arm_order, validate_answers


def bundle_index(bundles):
    indexed = {tuple(b['case_ids']): b for b in bundles}
    if len(indexed) != len(bundles):
        raise ValueError('duplicate occurrence identity')
    return indexed


def match_bundle(indexed, call):
    result = indexed[tuple(call['case_ids'])]
    if result['request_sha256'] != call['request_sha256']:
        raise ValueError('request content differs at the recorded occurrence')
    return result


def score(root, output):
    f, plan = verify(root)
    status, raw = sealed_run(root / 'run')
    if status['plan_sha256'] != f['plan_sha256'] or list(raw) != [r['trace_id'] for r in plan['records']]:
        raise ValueError('complete run required')
    cases = {c['trace_id']: c for c in plan['cases']}
    bundles = bundle_index(plan['bundles'])
    pairs, parity = [], []
    for i, (key, r) in enumerate(raw.items()):
        if set(r['arms']) != set(ARMS) or r['arm_order'] != list(arm_order(i)):
            raise ValueError('arm order/completeness differs')
        allanswers = {}
        for arm, a in r['arms'].items():
            if a['actual_model_calls'] != len(a['calls']):
                raise ValueError('wrong call accounting')
            answers = {}
            for call in a['calls']:
                ids = call['case_ids']
                if arm.endswith('_paired'):
                    req = match_bundle(bundles, call)
                else:
                    if len(ids) != 1:
                        raise ValueError('single request unexpectedly packed')
                    req = cases[ids[0]]
                if call['request_sha256'] != req['request_sha256'] or call['response']['usage']['input_tokens'] != req['input_tokens']:
                    raise ValueError('request/tokens changed')
                validate_answers(req['request'], call['response'])
                for cid in ids:
                    if cid in answers or cases[cid]['availability_guard'] or cases[cid]['request'] is None:
                        raise ValueError('repeated/guarded call')
                    if cases[cid]['parent_id'] != key:
                        raise ValueError('cross-episode answer')
                    qid = next(iter(cases[cid]['request']['questions']))
                    answers[cid] = call['response']['answers'][qid]
            if len(answers) != a['actual_scored_questions']:
                raise ValueError('wrong question accounting')
            allanswers[arm] = answers
        for arm in ARMS[1:]:
            for cid, a in allanswers[arm].items():
                b = allanswers['full_single'][cid]
                pairs.append(dict(trace_id=key, arm=arm, case_id=cid, answer_equal=a == b,
                    choice_equal=a['choice'] == b['choice'],
                    maximum_probability_difference=max(abs(a['probabilities'][k] - b['probabilities'][k]) for k in a['probabilities'])))
        parity.append(dict(trace_id=key,
            full_choice_equal=r['arms']['full_single']['choice'] == r['arms']['full_paired']['choice'],
            adaptive_choice_equal=r['arms']['adaptive_single']['choice'] == r['arms']['adaptive_paired']['choice'],
            adaptive_queries_equal=r['arms']['adaptive_single']['inference']['queries'] == r['arms']['adaptive_paired']['inference']['queries']))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / 'paired_answers.jsonl', pairs)
    write_jsonl(output / 'runtime_parity.jsonl', parity)
    write_json(output / 'seal.json', dict(prediction_sha256=status['prediction_sha256'], labels_read=False))
    labels = read_json(LABELS)
    rows = [{**r, 'label': labels[k]['source']} for k, r in raw.items()]
    metrics = {}
    for arm in ARMS:
        tt = sorted(r['arms'][arm]['wall_ms'] for r in rows)
        metrics[arm] = dict(n=len(rows), correct=sum(r['arms'][arm]['choice'] == r['label'] for r in rows),
            actual_model_calls=sum(r['arms'][arm]['actual_model_calls'] for r in rows),
            actual_scored_questions=sum(r['arms'][arm]['actual_scored_questions'] for r in rows),
            unused_prefetched_questions=sum(len(r['arms'][arm]['unused_prefetched_questions']) for r in rows),
            mean_wall_ms=sum(tt) / len(tt), median_wall_ms=(tt[15] + tt[16]) / 2, p95_wall_ms=tt[30],
            mean_http_ms=sum(r['arms'][arm]['model_http_sum_ms'] for r in rows) / len(rows),
            peak_allocated_mib=max(r['arms'][arm]['peak_allocated_mib'] for r in rows))
    report = dict(metrics=metrics, actual_model_calls=status['actual_model_calls'],
        parity={k: sum(not r[k] for r in parity) for k in ('full_choice_equal', 'adaptive_choice_equal', 'adaptive_queries_equal')},
        repeated_answer_mismatches=sum(not r['answer_equal'] for r in pairs),
        maximum_probability_difference=max(r['maximum_probability_difference'] for r in pairs),
        mean_ratios={a + '_over_' + b: metrics[a]['mean_wall_ms'] / metrics[b]['mean_wall_ms'] for a, b in (
            ('adaptive_single', 'full_single'), ('adaptive_single', 'full_paired'), ('adaptive_paired', 'full_paired'))},
        warmup_excluded=1, heldout_allowed=False, purpose=f['purpose'],
        scorer_sha256=sha256_file(__file__),
        reporting_fix='Index bundles by exact ordered case_ids, then verify the content hash. Identical request content can occur at distinct positions; the frozen original hash-only dictionary retained only the last occurrence. Original code, plans, outputs, selection and metric formulas are unchanged. Also reject cross-episode answer references.')
    write_jsonl(output / 'scored.jsonl', rows)
    write_json(output / 'metrics.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    score(a.root, a.output)
