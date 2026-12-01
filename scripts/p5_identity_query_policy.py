"""Exact active diagnosis in an explicit toy error model, not benchmark attribution."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
from fa_exp.io import write_json, sha256_file
from p5_origin_identifiability import enumerate_worlds, encoding, terminal_source


def entropy(values):
    counts = Counter(values)
    total = sum(counts.values())
    return -sum((n/total)*math.log2(n/total) for n in counts.values())


def public_observation(history):
    return encoding(history, 'independent_properties')


def query_value(history, query):
    kind, node, identity = query
    if kind == 'terminal_identity_present':
        return next(iter(history[-1])) in history[node]
    if kind == 'named_identity_present':
        return identity in history[node]
    raise ValueError('unknown query kind')


def queries(length):
    # Named identity facts include details that can be irrelevant to the surviving
    # error. Terminal-identity queries require a reader that can bind that identity.
    return tuple([('named_identity_present', v, e) for v in range(length) for e in range(2)] +
                 [('terminal_identity_present', v, None) for v in range(length-1)])


def partition(worlds, ids, query):
    result = defaultdict(list)
    for i in ids:
        result[query_value(worlds[i], query)].append(i)
    return {value: tuple(members) for value, members in result.items()}


def select_query(worlds, ids, available, objective):
    if not available or len({terminal_source(worlds[i]) for i in ids}) <= 1:
        return None
    best, best_gain = None, 0.0
    current = entropy([terminal_source(worlds[i]) for i in ids]) if objective == 'source' else math.log2(len(ids))
    for query in available:
        pieces = partition(worlds, ids, query)
        if len(pieces) < 2:
            continue
        residual = sum(len(members)/len(ids)*(entropy([terminal_source(worlds[i]) for i in members])
            if objective == 'source' else math.log2(len(members))) for members in pieces.values())
        gain = current-residual
        # Stable public query order breaks exact ties; no true source is consulted.
        if gain > best_gain+1e-12:
            best, best_gain = query, gain
    return best


def restrict(worlds, ids, query, answer):
    if answer is None:
        return ids
    selected = tuple(i for i in ids if query_value(worlds[i], query) == answer)
    if not selected:
        raise ValueError('observation contradicts every permitted world; do not force a root')
    return selected


def diagnose(worlds, initial, truth, objective, unavailable=frozenset()):
    ids, remaining = initial, list(queries(len(worlds[truth])))
    asked = []
    while len({terminal_source(worlds[i]) for i in ids}) > 1:
        if objective == 'chronological':
            possible = [q for q in remaining if q[0] == 'terminal_identity_present' and len(partition(worlds, ids, q)) > 1]
            query = possible[0] if possible else None
        else:
            query = select_query(worlds, ids, remaining, objective)
        if query is None:
            break
        # Query values are simulator observations, not a model or benchmark oracle.
        answer = None if query in unavailable else query_value(worlds[truth], query)
        ids = restrict(worlds, ids, query, answer)
        asked.append((query, answer))
        remaining.remove(query)
    roots = sorted({terminal_source(worlds[i]) for i in ids})
    return dict(sources=roots, chosen=roots[0] if len(roots) == 1 else None,
                queries=len(asked), transcript=asked, compatible_worlds=len(ids))


def optimal_expected_queries(worlds, initial):
    bank = queries(len(worlds[0]))

    @lru_cache(None)
    def solve(ids):
        if len({terminal_source(worlds[i]) for i in ids}) <= 1:
            return 0.0
        costs = []
        for query in bank:
            parts = partition(worlds, ids, query)
            if len(parts) > 1:
                costs.append(1+sum(len(group)/len(ids)*solve(group) for group in parts.values()))
        return min(costs) if costs else math.inf
    return solve(initial)


def run(output):
    results, details = {}, []
    for length in (3, 4, 5):
        worlds = enumerate_worlds(length=length)
        groups = defaultdict(list)
        for i, h in enumerate(worlds):
            groups[public_observation(h)].append(i)
        membership = {i: tuple(group) for group in groups.values() for i in group}
        result = dict(worlds=len(worlds), observed_groups=len(groups),
                      initially_ambiguous_worlds=sum(len({terminal_source(worlds[i]) for i in g}) > 1 for g in membership.values()), methods={})
        for method in ('source', 'world', 'chronological'):
            rows = []
            for i, h in enumerate(worlds):
                d = diagnose(worlds, membership[i], i, method)
                rows.append(d)
                if d['chosen'] != terminal_source(h):
                    raise AssertionError('exact noiseless source was not recovered')
                details.append(dict(length=length, world_id=i, method=method, **d))
            result['methods'][method] = dict(correct=sum(r['chosen'] == terminal_source(worlds[i]) for i, r in enumerate(rows)),
                mean_queries=sum(r['queries'] for r in rows)/len(rows), max_queries=max(r['queries'] for r in rows),
                total_queries=sum(r['queries'] for r in rows))
        result['noiseless_optimal_expected_queries'] = sum(len(g)/len(worlds)*optimal_expected_queries(worlds, tuple(g)) for g in groups.values())
        bank = queries(length)
        missing = [diagnose(worlds, membership[i], i, 'source', frozenset(bank)) for i in range(len(worlds))]
        result['all_queries_unknown'] = dict(unique=sum(r['chosen'] is not None for r in missing),
            incorrect_singleton=sum(r['chosen'] is not None and r['chosen'] != terminal_source(worlds[i]) for i, r in enumerate(missing)),
            note='Unknown is not false and never removes worlds; no repeated identical query.')
        # Deliberately corrupt one informative observation. This is a sensitivity
        # check demonstrating that the exact-world guarantee depends on correctness.
        corrupted, false_singletons = 0, 0
        for i in range(len(worlds)):
            query = select_query(worlds, membership[i], bank, 'source')
            if query is None:
                continue
            wrong = not query_value(worlds[i], query)
            ids = restrict(worlds, membership[i], query, wrong)
            roots = {terminal_source(worlds[j]) for j in ids}
            corrupted += 1
            false_singletons += len(roots) == 1 and terminal_source(worlds[i]) not in roots
        result['one_wrong_reader_answer'] = dict(corrupted_worlds=corrupted, false_unique_sources=false_singletons,
            note='No causal or calibration guarantee for a noisy language-model reader. A high score cannot certify a logical fact.')
        results[str(length)] = result
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'metrics.json', dict(results=results, source_sha256=sha256_file(__file__),
        parent_source_sha256=sha256_file(Path(__file__).with_name('p5_origin_identifiability.py')),
        actual_model_calls=0, benchmark_labels_read=False,
        scope='Exact finite mechanism study. Query answers come from an explicitly specified simulator. Root-directed expected information gain and decision trees are established methods; this is not novel attribution accuracy. Identity binding and noisy evidence are unresolved for real fixed logs.'))
    write_json(output/'decisions.json', details)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
