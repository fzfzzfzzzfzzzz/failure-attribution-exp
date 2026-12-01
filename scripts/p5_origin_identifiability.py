"""Exact finite counterexample: edge-origin classes erase terminal error identity."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from fa_exp.io import write_json, sha256_file


def origin_class(before, after):
    before, after = set(before), set(after)
    if after-before:
        return 'introduced'
    if after:
        return 'propagated'
    if before:
        return 'corrected'
    return 'no_active_error'


def attributes(before, after):
    before, after = set(before), set(after)
    return (bool(after-before), bool(after & before), bool(before-after))


def terminal_source(history):
    """One terminal error, with identity known; repair then recurrence starts a new episode."""
    if len(history[-1]) != 1:
        raise ValueError('terminal must contain exactly one active error')
    witness = next(iter(history[-1]))
    at = len(history)-1
    while at > 0 and witness in history[at-1]:
        at -= 1
    return at


def encoding(history, mode):
    occupancy = tuple(bool(state) for state in history)
    if mode == 'class_only':
        return tuple(origin_class(a, b) for a, b in zip(history, history[1:]))
    if mode == 'class_with_occupancy':
        return occupancy, encoding(history, 'class_only')
    if mode == 'independent_properties':
        return occupancy, tuple(attributes(a, b) for a, b in zip(history, history[1:]))
    if mode == 'identity_survival':
        witness = next(iter(history[-1]))
        return tuple(witness in state for state in history)
    raise ValueError('unknown observation encoding')


def enumerate_worlds(length=3, identities=2):
    # The anonymous error identities are synthetic simulator state, never benchmark answers.
    sets = [frozenset(i for i in range(identities) if mask & (1 << i)) for mask in range(2**identities)]
    return [tuple(history) for history in product(sets, repeat=length) if len(history[-1]) == 1]


def partitions(worlds, mode):
    groups = defaultdict(list)
    for history in worlds:
        groups[encoding(history, mode)].append(history)
    records = []
    for key, members in sorted(groups.items(), key=lambda p: repr(p[0])):
        counts = defaultdict(int)
        for h in members:
            counts[terminal_source(h)] += 1
        records.append(dict(observation=key, worlds=len(members), possible_sources=sorted(counts),
                            source_counts=dict(counts), unique=len(counts) == 1,
                            maximum_correct_for_single_choice=max(counts.values())))
    return records


def run(output):
    worlds = enumerate_worlds()
    report = {}
    for mode in ('class_only', 'class_with_occupancy', 'independent_properties', 'identity_survival'):
        groups = partitions(worlds, mode)
        report[mode] = dict(groups=len(groups), ambiguous_groups=sum(not r['unique'] for r in groups),
            worlds_in_ambiguous_groups=sum(r['worlds'] for r in groups if not r['unique']),
            single_choice_upper_bound_correct=sum(r['maximum_correct_for_single_choice'] for r in groups),
            uniform_world_count=len(worlds), exact_source_set_coverage=1.0, details=groups)
    first = (frozenset({0}), frozenset({0, 1}), frozenset({0}))
    second = (frozenset({0}), frozenset({0, 1}), frozenset({1}))
    assert encoding(first, 'independent_properties') == encoding(second, 'independent_properties')
    assert terminal_source(first) == 0 and terminal_source(second) == 1
    example = dict(graph=[[0, 1], [1, 2]], candidate_roots=[0, 1],
                   world_a=[sorted(s) for s in first], world_b=[sorted(s) for s in second],
                   observations=encoding(first, 'independent_properties'),
                   class_labels=encoding(first, 'class_only'), source_a=0, source_b=1,
                   distinction='At the final node, did the original error or the later additional error survive?')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'metrics.json', dict(results=report, explicit_counterexample=example, source_sha256=sha256_file(__file__),
        new_model_calls=0, benchmark_labels_read=False,
        assumptions='Synthetic chronological chain; two distinguishable errors; terminal has one active error. Identical error identity is assumed inherited while continuously present, and recurrence after absence is a new episode.',
        scope='Information-loss result for this explicit simulator, not a Who&When accuracy bound or a theorem about counterfactual decisive errors. Graph topology and edge classes/properties alone can be insufficient even if perfectly observed. Identity extraction and causal inheritance remain unproved on real logs.'))
    print(json.dumps({m: {k: v for k, v in r.items() if k != 'details'} for m, r in report.items()}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
