import sys
from pathlib import Path
from itertools import product
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_selective_ownership import worlds, roots, replay
from p5_property_ownership_v2 import ownership_worlds


def test_explicit_worlds_match_previous_complete_constraint_solver():
    for flat in product(('yes', 'no', 'unclear'), repeat=3):
        values = [list(flat), ['no']*3]
        edges, bank = worlds(values)
        for operations in product(('inherit', 'overwrite', 'unknown'), repeat=4):
            owned = [list(operations[:2]), list(operations[2:])]
            allowed = [w for w in bank if all(o == 'unknown' or w['operations'][i] == o for i, o in enumerate(operations))]
            _, audit = ownership_worlds(values, owned)
            assert roots(allowed) == audit['possible_earliest_repairs']


def test_redundant_wrong_inherit_does_not_create_contradiction():
    # First property is visibly corrected; second is first broken at final step.
    r = replay([['yes', 'no', 'no'], ['no', 'no', 'yes']],
               [['inherit', 'inherit'], ['inherit', 'inherit']],
               {'s0001': .8, 's0002': .1, 's0003': .1, 'unclear': 0.}, 'source_selective', 'test')
    assert r['choice'] == 's0003' and r['queries'] == []


def test_independent_same_value_reset_changes_origin():
    r = replay([['yes']*3], [['inherit', 'overwrite']],
               {'s0001': .8, 's0002': .1, 's0003': .1, 'unclear': 0.}, 'source_selective', 'test')
    assert r['choice'] == 's0003' and len(r['queries']) == 1


def test_unknown_answers_preserve_all_possibilities_without_repeat():
    r = replay([['yes']*3], [['unknown']*2],
               {'s0001': .8, 's0002': .1, 's0003': .1, 'unclear': 0.}, 'source_selective', 'test')
    assert r['roots'] == ['s0001', 's0002', 's0003']
    assert len(r['queries']) == 2 and r['initial_worlds'] == r['remaining_worlds']
