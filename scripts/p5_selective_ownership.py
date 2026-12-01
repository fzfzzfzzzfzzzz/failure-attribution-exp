"""Replay source-distinguishing operation queries on fixed sealed model answers."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import time
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p5_context_pilot import sealed_run
from p5_repair_frontier_control import first_repair
from p5_repair_prior_projection import select

PARENT = ROOT/'results/p5_operation_frames_v1'
SPAN = ROOT/'results/p5_span_ownership_v1'
PRIMARY = 'source_selective'
METHODS = (PRIMARY, 'chronological', 'reverse', 'world_balance') + tuple(f'random_{s}' for s in range(5))
GATE = dict(old_correct=29, fresh_correct=47, maximum_parent_correct_harms=0,
            maximum_selected_calls_fraction=.5, accepted_fact_accuracy=.9,
            accepted_class_accuracy=.8, maximum_false_constraint_on_unknown=0)


def worlds(values):
    """All binary copy/constant worlds consistent with accepted current values.

    Equal GOOD assignments are kept distinct here, even though they do not
    change repair roots, so a redundant ownership query is not silently treated
    as a true inherit label. This is a declared abstraction, not real replay.
    """
    if not values or not values[0] or len({len(r) for r in values}) != 1:
        raise ValueError('nonempty rectangular states required')
    if any(x not in ('yes', 'no', 'unclear') for row in values for x in row):
        raise ValueError('invalid value class')
    length = len(values[0]); edges = [(q, t) for q in range(len(values)) for t in range(1, length)]
    result = []
    for bits in product(*[(0, 1) if x == 'unclear' else (int(x == 'yes'),) for row in values for x in row]):
        history = [tuple(bits[q*length+t] for q in range(len(values))) for t in range(length)]
        choices = [('inherit', 'overwrite') if history[t-1][q] == history[t][q] else ('overwrite',) for q, t in edges]
        for operations in product(*choices):
            resets = [(t, q) for (q, t), op in zip(edges, operations) if op == 'overwrite']
            result.append(dict(history=history, operations=operations, root=first_repair(history, resets)))
    return edges, result


def roots(bank):
    return sorted({w['root'] for w in bank})


def parts(bank, q):
    return {v: [w for w in bank if w['operations'][q] == v] for v in ('inherit', 'overwrite')}


def pick(bank, available, method, order):
    current = roots(bank)
    if len(current) <= 1:
        return None
    options = []
    for q in available:
        branch = parts(bank, q)
        if not all(branch.values()):
            continue  # value facts already determine this operation
        counts = [len(roots(b)) for b in branch.values()]
        if method == PRIMARY:
            if min(counts) == len(current):
                continue  # neither answer can remove a possible repair root
            rank = (max(counts), sum(counts), max(map(len, branch.values())), order.index(q))
        elif method == 'world_balance':
            rank = (max(map(len, branch.values())), order.index(q))
        else:
            rank = (order.index(q),)
        options.append((rank, q))
    return min(options)[1] if options else None


def replay(values, ownership, prior, method, key):
    edges, bank = worlds(values); initial = len(bank)
    order = sorted(range(len(edges)), key=lambda i: (edges[i][1], edges[i][0]))
    if method in (PRIMARY, 'reverse', 'world_balance'):
        order.reverse()  # fixed latest-step/last-property tiebreak, no labels
    if method.startswith('random_'):
        seed = int.from_bytes(hashlib.sha256((key+'|'+method).encode()).digest()[:8], 'big')
        random.Random(seed).shuffle(order)
    remaining = list(order); asked = []
    while len(roots(bank)) > 1:
        q = pick(bank, remaining, method, order)
        if q is None:
            break
        before = roots(bank); prop, at = edges[q]; answer = ownership[prop][at-1]
        branch = parts(bank, q)
        if answer != 'unknown':
            if answer not in branch or not branch[answer]:
                raise AssertionError('eligible query must have two nonempty outcomes')
            bank = branch[answer]
        asked.append(dict(property=f'c{prop+1}', step_id=f's{at+1:04d}', answer=answer,
                          roots_before=before, roots_after=roots(bank), worlds_remaining=len(bank)))
        remaining.remove(q)
    possible = roots(bank)
    return dict(choice=select(possible, prior), roots=possible, queries=asked,
                initial_worlds=initial, remaining_worlds=len(bank))


def sources():
    return {n: sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,
        'p5_repair_frontier_control.py', 'p5_repair_prior_projection.py')}


def prepare(root):
    parent_seal = read_json(PARENT/'seal.json')
    if parent_seal['decisions_sha256'] != sha256_file(PARENT/'decisions.jsonl'):
        raise ValueError('parent decisions changed')
    status, raw = sealed_run(SPAN/'run')
    plan = read_json(SPAN/'inputs/plan.json')
    if status['plan_sha256'] != sha256_file(SPAN/'inputs/plan.json') or list(raw) != [c['trace_id'] for c in plan['cases']]:
        raise ValueError('complete sealed span bank required')
    priors = {r['trace_id']: r['prior'] for r in read_jsonl(ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl')}
    priors.update({r['trace_id']: r['prior'] for r in read_jsonl(ROOT/'results/p5_fresh_repair_stress_v2/comparison/decisions.jsonl')})
    tokens = {c['trace_id']: c['input_tokens'] for c in plan['cases']}
    parents = [PARENT/'seal.json', PARENT/'freeze.json', PARENT/'decisions.jsonl', PARENT/'comparison/scored.jsonl',
        PARENT/'comparison/ownership_scored.jsonl', SPAN/'run/status.json', SPAN/'run/predictions.jsonl', SPAN/'inputs/plan.json',
        ROOT/'results/p5_repair_prior_projection_v1/decisions.jsonl', ROOT/'results/p5_fresh_repair_stress_v2/comparison/decisions.jsonl']
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/'freeze.json', dict(source=sources(), parents={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in parents},
        primary=PRIMARY, gate=GATE, methods=METHODS,
        rule='Fixed accepted values, operation answers, root prior and candidate sets. Enumerate all binary copy/constant histories, including equal-value independent assignments. Primary queries only edges with two possible answers where at least one answer reduces the possible earliest-repair set. Minimax root count, total root count, maximum branch world count, then latest step/property break ties. Stop at singleton; unknown removes no world; fixed .55/.15 acceptance inherited. Project native prior only when every remaining world has a failure.',
        scope='Exploratory offline replay on previously seen authored mechanisms. This is standard active diagnosis under explicit assumptions, not a novelty claim. All 288 span calls were already executed; selected latency sums are counterfactual saved-work accounting, not measured adaptive end-to-end latency. Current-value/root cost remains mandatory.',
        gate_meaning='A NEW selective-query hypothesis: preserve I107 source-correct cases, reach old29/fresh47, halve actual span calls, and accepted selected constraints >=90% correct and >=80% per represented class with no false constraint on unknown. Passing permits a separately frozen selective mechanism confirmation only. It does not reverse I107 all-operation failure or authorize real heldout.'))
    pending = []
    for row in read_jsonl(PARENT/'decisions.jsonl'):
        results = {}; key = row['trace_id']; group = row['group']
        for method in METHODS:
            start = time.perf_counter_ns()
            rr = replay(row['states'], row['ownership'], priors[key]['probabilities'], method, group+'__'+key)
            rr['program_ms'] = (time.perf_counter_ns()-start)/1e6
            qkeys = [f"{group}__{key}__{q['property']}__{q['step_id']}" for q in rr['queries']]
            rr['selected_actual_model_calls'] = sum(raw[k]['response'] is not None for k in qkeys)
            rr['selected_input_tokens'] = sum(tokens[k] for k in qkeys if raw[k]['response'] is not None)
            rr['replayed_selected_ms'] = sum(raw[k]['latency_ms'] for k in qkeys if raw[k]['response'] is not None)
            results[method] = rr
        pending.append(dict(trace_id=key, group=group, family=row['family'], states=row['states'],
            ownership=row['ownership'], previous_choices=row['choices'], methods=results))
    write_jsonl(root/'decisions.jsonl', pending)
    write_json(root/'seal.json', dict(decisions_sha256=sha256_file(root/'decisions.jsonl'), freeze_sha256=sha256_file(root/'freeze.json'), labels_read=False))
    print(json.dumps(dict(records=len(pending), freeze_sha256=sha256_file(root/'freeze.json'), new_model_calls=0)))


def score(root, output):
    f = read_json(root/'freeze.json'); seal = read_json(root/'seal.json')
    if f['source'] != sources() or f['gate'] != GATE:
        raise ValueError('source/gate changed')
    for p, h in f['parents'].items():
        if sha256_file(ROOT/p) != h:
            raise ValueError('parent changed: '+p)
    if seal['freeze_sha256'] != sha256_file(root/'freeze.json') or seal['decisions_sha256'] != sha256_file(root/'decisions.jsonl'):
        raise ValueError('seal changed')
    labels = {(r['group'], r['trace_id']): r for r in read_jsonl(PARENT/'comparison/scored.jsonl')}
    ops = {(r['group'], r['trace_id'], r['property'], r['step_id']): r['label'] for r in read_jsonl(PARENT/'comparison/ownership_scored.jsonl')}
    rows = [{**r, 'label': labels[(r['group'], r['trace_id'])]['label'], 'variant': labels[(r['group'], r['trace_id'])]['variant']} for r in read_jsonl(root/'decisions.jsonl')]
    metrics = {}; queries = []
    for method in METHODS:
        selected = []
        for r in rows:
            for q in r['methods'][method]['queries']:
                selected.append(dict(method=method, group=r['group'], trace_id=r['trace_id'], **q,
                    label=ops[(r['group'], r['trace_id'], q['property'], q['step_id'])]))
        queries.extend(selected)
        accepted = [q for q in selected if q['answer'] != 'unknown']
        groups = {}
        for group in ('old', 'fresh'):
            rr = [r for r in rows if r['group'] == group]
            groups[group] = dict(n=len(rr), correct=sum(r['methods'][method]['choice'] == r['label'] for r in rr),
                by_variant={v: sum(r['variant'] == v and r['methods'][method]['choice'] == r['label'] for r in rr) for v in sorted({r['variant'] for r in rr})},
                regressions_from_full=sum(r['previous_choices']['grammatical_frame_projection'] == r['label'] and r['methods'][method]['choice'] != r['label'] for r in rr),
                mean_selected_model_calls=sum(r['methods'][method]['selected_actual_model_calls'] for r in rr)/len(rr),
                replayed_selected_mean_ms=sum(r['methods'][method]['replayed_selected_ms'] for r in rr)/len(rr))
        accuracy = dict(n=len(accepted), correct=sum(q['answer'] == q['label'] for q in accepted),
            by_class={c: dict(n=sum(q['label'] == c for q in accepted), correct=sum(q['label'] == c and q['answer'] == c for q in accepted)) for c in ('inherit', 'overwrite', 'unknown')},
            false_constraint_on_unknown=sum(q['label'] == 'unknown' for q in accepted))
        metrics[method] = dict(groups=groups, all_selected_queries=len(selected), accepted_facts=accuracy,
            selected_actual_model_calls=sum(r['methods'][method]['selected_actual_model_calls'] for r in rows),
            selected_input_tokens=sum(r['methods'][method]['selected_input_tokens'] for r in rows))
    main = metrics[PRIMARY]; a = main['accepted_facts']
    passed = (main['groups']['old']['correct'] >= 29 and main['groups']['fresh']['correct'] >= 47 and
        all(g['regressions_from_full'] == 0 for g in main['groups'].values()) and main['selected_actual_model_calls'] <= 144 and
        a['n'] > 0 and a['correct'] >= .9*a['n'] and all(v['correct'] >= .8*v['n'] for v in a['by_class'].values()) and a['false_constraint_on_unknown'] == 0)
    result = dict(primary=PRIMARY, metrics=metrics, new_model_calls=0, full_reader_actual_calls=288,
        reused_mandatory_value_root_calls=560, independent_selective_confirmation_allowed=passed, heldout_allowed=False, scope=f['scope'])
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output/'scored.jsonl', rows); write_jsonl(output/'selected_queries.jsonl', queries)
    write_jsonl(output/'failure_cases.jsonl', [r for r in rows if r['methods'][PRIMARY]['choice'] != r['label']])
    write_json(output/'metrics.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('phase', choices=('prepare', 'score'))
    p.add_argument('--root', type=Path, required=True); p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.phase == 'prepare': prepare(a.root)
    else: score(a.root, a.output)
