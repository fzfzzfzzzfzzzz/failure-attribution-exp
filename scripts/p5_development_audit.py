"""Offline full-development attribution error decomposition; never used as model input."""
from collections import Counter
import json
from p3f_common import ROOT, OUT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_replacement_rules import replacements
from p5_origin_validation import veto
from fa_exp.eval.score import score_pair
from p2_common import public_actor


def main():
    prior_root = ROOT/'results/p5_path_evidence_v1'
    current = ROOT/'results/p5_origin_validation_v1'
    oldplan = read_json(prior_root/'dev_inputs/plan.json')
    oldstatus, oldrows = sealed_run(prior_root/'dev_run')
    originstatus, oldorigins = sealed_run(ROOT/'results/p5_origin_v1/dev_run')
    newplan = read_json(current/'remaining_dev_inputs/plan.json')
    newstatus, newrows = sealed_run(current/'remaining_dev_review')
    origins, neworigins = sealed_run(current/'remaining_dev_origins')
    for status, path in ((oldstatus, prior_root/'dev_inputs/plan.json'),
                         (originstatus, ROOT/'results/p5_origin_v1/dev_inputs/plan.json'),
                         (newstatus, current/'remaining_dev_inputs/plan.json'),
                         (origins, current/'remaining_dev_origin_inputs/plan.json')):
        if status['plan_sha256'] != sha256_file(path):
            raise ValueError('sealed plan mismatch')
    pending = []
    for case in oldplan['cases']:
        key = case['trace_id']; row = oldrows[key]
        base = row['response']['answers']['decisive_step']
        review = row['review_calls'][row['review_call_source']['path_review']]['response']['answers']['decisive_step'] if row['route'] == 'review' else None
        pending.append(dict(trace_id=key, route=row['route'], pool=case['fixed_pools']['union'],
                            headers=case['headers'], base=base, review=review,
                            excerpt=row['methods']['excerpt_review']['pred_step_id'],
                            origin=oldorigins[key]['response'], cohort='original24'))
    for case in newplan['records']:
        key = case['trace_id']
        raw = newrows[key+'__path_review']['response']
        excerpt = newrows[key+'__excerpt_review']['response']
        from p5_union_pilot import choose_review
        pending.append(dict(trace_id=key, route=case['route'], pool=case['candidate_pool'],
                            headers=case['headers'], base=case['base_answer'],
                            review=raw['answers']['decisive_step'] if raw else None,
                            excerpt=choose_review(case['base_answer']['choice'], excerpt['answers']['decisive_step']) if excerpt else case['base_answer']['choice'],
                            origin=neworigins[key]['response'], cohort='remaining116'))
    if set(r['trace_id'] for r in pending) != set(frozen()['splits']['dev']) or len(pending) != 140:
        raise ValueError('full development membership mismatch')
    # All selection logic precedes reading scoring labels.
    for row in pending:
        base = row['base']['choice']
        selections = dict.fromkeys(('p3_kev', 'path_original', 'path_margin', 'origin_veto'), base)
        selections['excerpt_review'] = row['excerpt']
        if row['review']:
            changes, _ = replacements(row['base'], row['review'])
            selections.update(path_original=changes['original'], path_margin=changes['margin_only'], origin_veto=changes['margin_only'])
        if row['origin'] and veto(row['origin']['answers']['error_origin']):
            selections['origin_veto'] = base
        row['selected'] = selections
    labels = {r['trace_id']:r for r in read_jsonl(OUT/'evaluation/lr2e-5_s42/dev/scored_predictions.jsonl')}
    rows = []
    for row in pending:
        gold = labels[row['trace_id']]
        actors = {h['step_id']:public_actor(h['agent_id']) for h in row['headers']}
        methods = {m: score_pair(dict(pred_step_id=s, pred_agent_id=actors[s], valid_output=True), gold)
                   for m,s in row['selected'].items()}
        correct_pool = bool(set(row['pool']) & set(gold['gold_step_ids']))
        base_rank = min(sorted(row['base']['probabilities'], key=lambda s:-row['base']['probabilities'][s]).index(s)+1 for s in gold['gold_step_ids'])
        rows.append(dict(trace_id=row['trace_id'], cohort=row['cohort'], route=row['route'],
                         candidate_pool=row['pool'], gold_step_ids=gold['gold_step_ids'],
                         gold_in_pool=correct_pool, base_gold_rank=base_rank,
                         review_top_correct=row['review']['choice'] in gold['gold_step_ids'] if row['review'] else None,
                         selected=row['selected'], methods=methods))
    metrics = {}
    for method in rows[0]['methods']:
        metrics[method] = dict(n=len(rows), step=sum(r['methods'][method]['step_correct'] for r in rows),
            joint=sum(r['methods'][method]['joint_correct'] for r in rows),
            replacements=sum(r['selected'][method]!=r['selected']['p3_kev'] for r in rows),
            wrong_replacements=sum(r['selected'][method]!=r['selected']['p3_kev'] and not r['methods'][method]['step_correct'] for r in rows),
            harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][method]['step_correct'] for r in rows),
            rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][method]['step_correct'] for r in rows))
    errors = [r for r in rows if not r['methods']['p3_kev']['step_correct']]
    decomposition = dict(base_errors=len(errors), routes=dict(Counter(r['route'] for r in rows)),
        base_error_routes=dict(Counter(r['route'] for r in errors)),
        base_errors_gold_in_pool=sum(r['gold_in_pool'] for r in errors),
        review_base_errors_with_gold_in_pool=sum(r['route']=='review' and r['gold_in_pool'] for r in errors),
        review_base_errors_correct_raw_top=sum(r['review_top_correct'] is True for r in errors),
        effective_pool_oracle=sum(r['methods']['p3_kev']['step_correct'] or (r['route']=='review' and r['gold_in_pool']) for r in rows),
        pool_recall=sum(r['gold_in_pool'] for r in rows))
    output=current/'full_dev_audit'
    output.mkdir(exist_ok=False)
    write_jsonl(output/'scored_predictions.jsonl', rows)
    write_jsonl(output/'base_error_decomposition.jsonl', errors)
    write_json(output/'metrics.json', dict(metrics=metrics, decomposition=decomposition,
        interpretation='Offline development-only diagnosis; pooled prior and new actual model outputs. Not a fresh baseline run.',
        source_sha256=sha256_file(__file__)))
    print(json.dumps(dict(metrics=metrics, decomposition=decomposition), indent=2))


if __name__ == '__main__': main()
