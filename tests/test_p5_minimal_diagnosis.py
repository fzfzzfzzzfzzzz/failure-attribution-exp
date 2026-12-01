import sys
from pathlib import Path
from itertools import combinations
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_minimal_diagnosis import diagnoses,choose


def powerset(items):
    return [frozenset(c) for n in range(len(items)+1) for c in combinations(items,n)]


def brute(conflicts,universe):
    hitting=[s for s in powerset(universe) if all(s&c for c in conflicts)]
    return {s for s in hitting if not any(t<s for t in hitting)}


def test_unique_intersection_does_not_exclude_two_independent_causes():
    assert choose([['a','b'],['b','c']],['a','b','c'])==dict(minimal_explanations=[['b'],['a','c']],possible_sources=['a','b','c'],unique_candidate=None)


def test_all_small_three_node_conflict_families_match_exhaustive_search():
    universe=['a','b','c'];possible=powerset(universe)
    for family in powerset(possible):
        assert set(map(frozenset,diagnoses(family)))==brute(family,universe)


def test_outside_pool_source_keeps_ambiguity():
    assert choose([['outside','b']],['b'])['unique_candidate'] is None


def test_duplicate_and_redundant_conflicts_do_not_amplify_support():
    assert diagnoses([['b'],['a','b'],['b']])==[['b']]


def test_multi_fault_diagnosis_does_not_force_a_single_blame():
    assert choose([['a'],['b']],['a','b'])['unique_candidate'] is None
