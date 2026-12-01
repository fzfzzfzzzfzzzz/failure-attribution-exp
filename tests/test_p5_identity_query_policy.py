import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_identity_query_policy import (diagnose, public_observation, queries, restrict,
                                     select_query, optimal_expected_queries)
from p5_origin_identifiability import enumerate_worlds, terminal_source


def test_ambiguous_edge_attributes_resolved_by_surviving_identity():
    worlds = [(frozenset({0}), frozenset({0, 1}), frozenset({0})),
              (frozenset({0}), frozenset({0, 1}), frozenset({1}))]
    assert public_observation(worlds[0]) == public_observation(worlds[1])
    assert optimal_expected_queries(worlds, (0, 1)) == 1
    for truth in range(2):
        result = diagnose(worlds, (0, 1), truth, 'source')
        assert result['chosen'] == terminal_source(worlds[truth])
        assert result['queries'] == 1


def test_unknown_preserves_possibilities_and_queries_are_not_repeated():
    worlds = enumerate_worlds(3)
    ids = tuple(range(len(worlds)))
    q = select_query(worlds, ids, queries(3), 'source')
    assert restrict(worlds, ids, q, None) is ids
    result = diagnose(worlds, ids, 0, 'source', frozenset(queries(3)))
    assert result['chosen'] is None
    assert len({tuple(q) for q, _ in result['transcript']}) == result['queries']


def test_greedy_query_uses_possible_worlds_not_actual_root():
    worlds = enumerate_worlds(4)
    groups = {}
    for i, h in enumerate(worlds):
        groups.setdefault(public_observation(h), []).append(i)
    for ids in groups.values():
        first_queries = []
        for truth in ids:
            result = diagnose(worlds, tuple(ids), truth, 'source')
            assert result['chosen'] == terminal_source(worlds[truth])
            if result['transcript']:
                first_queries.append(result['transcript'][0][0])
        assert len(set(first_queries)) <= 1
