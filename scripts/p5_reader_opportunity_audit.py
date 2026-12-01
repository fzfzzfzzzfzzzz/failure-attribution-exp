"""Label-offline upper bound for an unchanged reader's possible replacement actions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file


def run(output):
    rp = ROOT/'results/p5_demand_transfer_v1/records.json'
    records = read_json(rp)
    actions = []
    for r in records:
        eligible = set(r['eligibility']['sources']) & set(r['pool'])
        if r['budget_fallback'] or r['eligibility']['missing'] or r['route'] != 'review':
            eligible = set()
        actions.append(dict(trace_id=r['trace_id'], split=r['split'], partition=r['calibration_partition'],
                            base=r['base_answer']['choice'], possible_semantic_actions=sorted(eligible),
                            local_query_count=len(r['current_request_ids']), symbol=r['symbolic_choice']))
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'public_actions.jsonl', actions)
    write_json(output/'action_seal.json', dict(source_sha256=sha256_file(__file__), records_sha256=sha256_file(rp),
                                              public_actions_sha256=sha256_file(output/'public_actions.jsonl'), benchmark_labels_read=False))
    from prepare_p3_pilot import selected_labels
    labels = selected_labels({r['trace_id'] for r in actions})
    scored = []
    for r in actions:
        gold = set(labels[r['trace_id']]['gold_step_ids'])
        base_correct = r['base'] in gold
        reachable = sorted(gold & set(r['possible_semantic_actions']))
        scored.append({**r, 'base_step_correct': base_correct, 'semantic_rescue_possible': not base_correct and bool(reachable),
                       'correct_action_count': len(reachable), 'symbolic_rescue_possible': not base_correct and r['symbol'] in gold})
    summary = {}
    for cohort, rows in [('train', [r for r in scored if r['split'] == 'train']), ('dev', [r for r in scored if r['split'] == 'dev'])]+[
            ('train_'+part, [r for r in scored if r['split'] == 'train' and r['partition'] == part]) for part in ('calibration', 'validation')]:
        base = sum(r['base_step_correct'] for r in rows)
        opportunity = sum(r['semantic_rescue_possible'] for r in rows)
        summary[cohort] = dict(n=len(rows), base_step=base, maximum_semantic_rescues=opportunity,
                               oracle_step_with_no_harm=base+opportunity, traces_with_semantic_action=sum(bool(r['possible_semantic_actions']) for r in rows),
                               erroneous_traces_with_semantic_action=sum(not r['base_step_correct'] and bool(r['possible_semantic_actions']) for r in rows),
                               possible_semantic_rescue_ids=[r['trace_id'] for r in rows if r['semantic_rescue_possible']])
    write_jsonl(output/'scored_actions.jsonl', scored)
    write_json(output/'metrics.json', dict(metrics=summary, new_model_calls=0, no_labels_in_requests=True,
        scope='Post-seal descriptive action-set upper bound for existing I53/I59 local-request selection. Does not change a failed gate or authorize heldout. Perfect local classification may still fail to attain this optimistic bound.'))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
